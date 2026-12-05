"""
data_ingestion.py
3-Layer Hybrid Financial Data Ingestion Engine for CreditLens AI:
1. Live yfinance fetcher for NSE (.NS) equities with local pickle/JSON caching
2. Smart line-item mapper with explicit missing-data tracking (never silently fills 0)
3. Built-in realistic NSE Demo Dataset fallback (for offline / viva resilience)
"""

import os
import json
import math
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache_data")
os.makedirs(CACHE_DIR, exist_ok=True)

# Curated NSE Sector Presets for Credit Analysis
SECTOR_PRESETS = {
    "Steel & Metals (Capital Intensive / Cyclical)": {
        "target": "TATASTEEL.NS",
        "peers": ["JSWSTEEL.NS", "JINDALSTEL.NS", "SAIL.NS"],
        "is_manufacturing": True,
    },
    "Automobiles & OEM (Working Capital & Capex)": {
        "target": "TATAMOTORS.NS",
        "peers": ["M&M.NS", "MARUTI.NS", "ASHOKLEY.NS"],
        "is_manufacturing": True,
    },
    "IT Services (Cash-Rich / Non-Manufacturing)": {
        "target": "TCS.NS",
        "peers": ["INFY.NS", "WIPRO.NS", "HCLTECH.NS"],
        "is_manufacturing": False,
    },
    "FMCG & Consumer (High Cash Conversion)": {
        "target": "HINDUNILVR.NS",
        "peers": ["ITC.NS", "NESTLEIND.NS", "DABUR.NS"],
        "is_manufacturing": True,
    },
    "Demo Mode: Healthy vs. Stressed Auto Ancillary (Offline)": {
        "target": "APEXAUTO.DEMO",
        "peers": ["BHARATFORG.DEMO", "MOTHERSON.DEMO", "SUNDRMFAST.DEMO"],
        "is_manufacturing": True,
    },
}

# Field synonym mapping for yfinance financial statements
INCOME_MAP = {
    "revenue": ["Total Revenue", "Operating Revenue", "Revenue"],
    "cogs": ["Cost Of Revenue", "Reconciled Cost Of Revenue"],
    "gross_profit": ["Gross Profit"],
    "ebitda": ["EBITDA", "Normalized EBITDA"],
    "ebit": ["EBIT", "Operating Income", "Total Operating Income As Reported"],
    "ebt": ["Pretax Income", "Income Before Tax"],
    "net_income": ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"],
    "interest_expense": ["Interest Expense", "Interest Expense Non Operating", "Net Interest Income"],
    "depreciation": ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement", "Depreciation"],
    "sga": ["Selling General And Administration", "General And Administrative Expense", "Selling And Marketing Expense"],
}

BALANCE_MAP = {
    "total_assets": ["Total Assets"],
    "current_assets": ["Current Assets", "Total Current Assets"],
    "cash": ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", "Cash Financial"],
    "short_term_investments": ["Other Short Term Investments", "Short Term Investments"],
    "receivables": ["Receivables", "Accounts Receivable", "Gross Accounts Receivable"],
    "inventory": ["Inventory", "Inventories"],
    "ppe_net": ["Net PPE", "Properties", "Gross PPE"],
    "total_liabilities": ["Total Liabilities Net Minority Interest", "Total Liabilities"],
    "current_liabilities": ["Current Liabilities", "Total Current Liabilities"],
    "payables": ["Payables", "Accounts Payable", "Payables And Accrued Expenses"],
    "current_debt": ["Current Debt", "Current Debt And Capital Lease Obligation"],
    "long_term_debt": ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
    "total_debt": ["Total Debt"],
    "total_equity": ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"],
    "retained_earnings": ["Retained Earnings"],
}

CASHFLOW_MAP = {
    "cfo": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Total Cash From Operating Activities"],
    "cfi": ["Investing Cash Flow", "Cash Flow From Continuing Investing Activities"],
    "cff": ["Financing Cash Flow", "Cash Flow From Continuing Financing Activities"],
    "capex": ["Capital Expenditure", "Purchase Of PPE"],
    "depreciation_cf": ["Depreciation And Amortization", "Depreciation Amortization Depletion", "Depreciation"],
}


def _safe_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except Exception:
        return None


def _extract_row(df: pd.DataFrame, candidates: List[str], col) -> Optional[float]:
    if df is None or df.empty or col not in df.columns:
        return None
    idx_lower = {str(i).strip().lower(): i for i in df.index}
    for cand in candidates:
        key = cand.strip().lower()
        if key in idx_lower:
            val = _safe_float(df.loc[idx_lower[key], col])
            if val is not None:
                return val
    return None


def _build_demo_company(ticker: str) -> Dict:
    """
    Built-in realistic Indian corporate demo datasets (values in INR Crores)
    so the app can be tested/demonstrated offline or during live presentations.
    Includes APEXAUTO.DEMO (modeled after a classic credit red-flag case:
    rising revenue & EBITDA, 1.8x Current Ratio, but collapsing CFO & exploding receivables).
    """
    demo_db = {
        "APEXAUTO.DEMO": {
            "meta": {
                "ticker": "APEXAUTO.DEMO",
                "name": "Apex Auto Components Ltd. (Demo Case)",
                "sector": "Consumer Cyclical",
                "industry": "Auto Parts",
                "market_cap_cr": 1450.0,
                "current_price": 242.5,
                "currency": "INR",
                "is_manufacturing": True,
                "source": "Built-in Credit Case Dataset",
            },
            # 4 years ascending: FY23, FY24, FY25, FY26
            "years": ["FY2023", "FY2024", "FY2025", "FY2026"],
            "data": {
                "revenue":            [1150.0, 1320.0, 1500.0, 1800.0],
                "cogs":               [740.0,  855.0,  960.0,  1135.0],
                "gross_profit":       [410.0,  465.0,  540.0,  665.0],
                "ebitda":             [138.0,  158.0,  180.0,  225.0],
                "ebit":               [102.0,  118.0,  136.0,  177.0],
                "ebt":                [82.0,   96.0,   112.0,  135.0],
                "net_income":         [64.0,   75.0,   90.0,   105.0],
                "interest_expense":   [20.0,   22.0,   24.0,   42.0],
                "depreciation":       [36.0,   40.0,   44.0,   48.0],
                "sga":                [125.0,  148.0,  175.0,  220.0],
                "total_assets":       [920.0,  1050.0, 1200.0, 1500.0],
                "current_assets":     [460.0,  540.0,  630.0,  810.0],
                "cash":               [65.0,   58.0,   60.0,   40.0],
                "short_term_investments": [25.0, 22.0, 20.0,   10.0],
                "receivables":        [170.0,  210.0,  250.0,  390.0],
                "inventory":          [155.0,  175.0,  200.0,  300.0],
                "ppe_net":            [410.0,  450.0,  495.0,  590.0],
                "total_liabilities":  [480.0,  550.0,  630.0,  865.0],
                "current_liabilities":[260.0,  305.0,  350.0,  450.0],
                "payables":           [135.0,  150.0,  165.0,  180.0],
                "current_debt":       [85.0,   110.0,  135.0,  210.0],
                "long_term_debt":     [210.0,  235.0,  265.0,  395.0],
                "total_debt":         [295.0,  345.0,  400.0,  605.0],
                "total_equity":       [440.0,  500.0,  570.0,  635.0],
                "retained_earnings":  [220.0,  275.0,  345.0,  410.0],
                "cfo":                [118.0,  125.0,  135.0,  45.0],
                "cfi":                [-75.0,  [-82.0][0], -90.0, -145.0],
                "cff":                [-25.0,  -35.0,  -40.0,  85.0],
                "capex":              [-70.0,  -80.0,  -88.0,  -140.0],
            },
        },
        "BHARATFORG.DEMO": {
            "meta": {
                "ticker": "BHARATFORG.DEMO",
                "name": "Bharat Forgings Peer Ltd. (Demo)",
                "sector": "Consumer Cyclical",
                "industry": "Auto Parts",
                "market_cap_cr": 4800.0,
                "current_price": 1120.0,
                "currency": "INR",
                "is_manufacturing": True,
                "source": "Built-in Credit Case Dataset",
            },
            "years": ["FY2023", "FY2024", "FY2025", "FY2026"],
            "data": {
                "revenue":            [1950.0, 2120.0, 2290.0, 2480.0],
                "cogs":               [1180.0, 1275.0, 1370.0, 1475.0],
                "gross_profit":       [770.0,  845.0,  920.0,  1005.0],
                "ebitda":             [350.0,  390.0,  425.0,  465.0],
                "ebit":               [265.0,  300.0,  330.0,  365.0],
                "ebt":                [235.0,  270.0,  300.0,  335.0],
                "net_income":         [176.0,  203.0,  225.0,  252.0],
                "interest_expense":   [30.0,   30.0,   30.0,   30.0],
                "depreciation":       [85.0,   90.0,   95.0,   100.0],
                "sga":                [220.0,  235.0,  250.0,  265.0],
                "total_assets":       [2100.0, 2260.0, 2420.0, 2590.0],
                "current_assets":     [820.0,  910.0,  995.0,  1090.0],
                "cash":               [210.0,  255.0,  305.0,  360.0],
                "short_term_investments": [80.0, 95.0, 110.0,  130.0],
                "receivables":        [260.0,  275.0,  290.0,  305.0],
                "inventory":          [240.0,  255.0,  265.0,  275.0],
                "ppe_net":            [1080.0, 1140.0, 1200.0, 1260.0],
                "total_liabilities":  [880.0,  900.0,  910.0,  915.0],
                "current_liabilities":[410.0,  425.0,  435.0,  445.0],
                "payables":           [245.0,  260.0,  275.0,  290.0],
                "current_debt":       [80.0,   75.0,   70.0,   65.0],
                "long_term_debt":     [410.0,  405.0,  395.0,  380.0],
                "total_debt":         [490.0,  480.0,  465.0,  445.0],
                "total_equity":       [1220.0, 1360.0, 1510.0, 1675.0],
                "retained_earnings":  [860.0,  1000.0, 1150.0, 1315.0],
                "cfo":                [310.0,  355.0,  390.0,  428.0],
                "cfi":                [-165.0, -175.0, -180.0, -190.0],
                "cff":                [-110.0, -135.0, -160.0, -183.0],
                "capex":              [-160.0, -170.0, -175.0, -185.0],
            },
        },
        "MOTHERSON.DEMO": {
            "meta": {
                "ticker": "MOTHERSON.DEMO",
                "name": "Motherson Auto Systems Peer Ltd. (Demo)",
                "sector": "Consumer Cyclical",
                "industry": "Auto Parts",
                "market_cap_cr": 3200.0,
                "current_price": 178.0,
                "currency": "INR",
                "is_manufacturing": True,
                "source": "Built-in Credit Case Dataset",
            },
            "years": ["FY2023", "FY2024", "FY2025", "FY2026"],
            "data": {
                "revenue":            [1680.0, 1810.0, 1940.0, 2090.0],
                "cogs":               [1075.0, 1150.0, 1230.0, 1320.0],
                "gross_profit":       [605.0,  660.0,  710.0,  770.0],
                "ebitda":             [225.0,  250.0,  270.0,  295.0],
                "ebit":               [160.0,  182.0,  198.0,  218.0],
                "ebt":                [122.0,  144.0,  160.0,  180.0],
                "net_income":         [92.0,   108.0,  120.0,  135.0],
                "interest_expense":   [38.0,   38.0,   38.0,   38.0],
                "depreciation":       [65.0,   68.0,   72.0,   77.0],
                "sga":                [195.0,  208.0,  220.0,  236.0],
                "total_assets":       [1620.0, 1730.0, 1850.0, 1980.0],
                "current_assets":     [610.0,  665.0,  720.0,  785.0],
                "cash":               [125.0,  140.0,  158.0,  178.0],
                "short_term_investments": [35.0, 40.0, 45.0,   50.0],
                "receivables":        [225.0,  242.0,  258.0,  275.0],
                "inventory":          [205.0,  220.0,  235.0,  252.0],
                "ppe_net":            [840.0,  890.0,  945.0,  1000.0],
                "total_liabilities":  [860.0,  890.0,  925.0,  960.0],
                "current_liabilities":[405.0,  425.0,  445.0,  470.0],
                "payables":           [215.0,  230.0,  245.0,  260.0],
                "current_debt":       [110.0,  112.0,  115.0,  118.0],
                "long_term_debt":     [415.0,  420.0,  430.0,  435.0],
                "total_debt":         [525.0,  532.0,  545.0,  553.0],
                "total_equity":       [760.0,  840.0,  925.0,  1020.0],
                "retained_earnings":  [480.0,  560.0,  645.0,  740.0],
                "cfo":                [190.0,  212.0,  230.0,  252.0],
                "cfi":                [-120.0, -125.0, -135.0, -140.0],
                "cff":                [-55.0,  -72.0,  -77.0,  -92.0],
                "capex":              [-115.0, -122.0, -130.0, -136.0],
            },
        },
        "SUNDRMFAST.DEMO": {
            "meta": {
                "ticker": "SUNDRMFAST.DEMO",
                "name": "Sundram Precision Fasteners Peer Ltd. (Demo)",
                "sector": "Consumer Cyclical",
                "industry": "Auto Parts",
                "market_cap_cr": 3950.0,
                "current_price": 945.0,
                "currency": "INR",
                "is_manufacturing": True,
                "source": "Built-in Credit Case Dataset",
            },
            "years": ["FY2023", "FY2024", "FY2025", "FY2026"],
            "data": {
                "revenue":            [1420.0, 1540.0, 1660.0, 1790.0],
                "cogs":               [840.0,  910.0,  978.0,  1050.0],
                "gross_profit":       [580.0,  630.0,  682.0,  740.0],
                "ebitda":             [262.0,  288.0,  312.0,  340.0],
                "ebit":               [205.0,  228.0,  248.0,  272.0],
                "ebt":                [191.0,  215.0,  236.0,  260.0],
                "net_income":         [143.0,  161.0,  177.0,  195.0],
                "interest_expense":   [14.0,   13.0,   12.0,   12.0],
                "depreciation":       [57.0,   60.0,   64.0,   68.0],
                "sga":                [168.0,  179.0,  192.0,  204.0],
                "total_assets":       [1310.0, 1425.0, 1545.0, 1680.0],
                "current_assets":     [550.0,  610.0,  675.0,  750.0],
                "cash":               [145.0,  175.0,  212.0,  255.0],
                "short_term_investments": [55.0, 65.0, 75.0,   85.0],
                "receivables":        [185.0,  198.0,  210.0,  222.0],
                "inventory":          [175.0,  185.0,  196.0,  208.0],
                "ppe_net":            [660.0,  705.0,  755.0,  810.0],
                "total_liabilities":  [430.0,  445.0,  455.0,  465.0],
                "current_liabilities":[245.0,  258.0,  268.0,  278.0],
                "payables":           [155.0,  165.0,  175.0,  185.0],
                "current_debt":       [45.0,   42.0,   40.0,   38.0],
                "long_term_debt":     [160.0,  155.0,  150.0,  145.0],
                "total_debt":         [205.0,  197.0,  190.0,  183.0],
                "total_equity":       [880.0,  980.0,  1090.0, 1215.0],
                "retained_earnings":  [620.0,  720.0,  830.0,  955.0],
                "cfo":                [225.0,  250.0,  275.0,  302.0],
                "cfi":                [-110.0, -115.0, -125.0, -135.0],
                "cff":                [-85.0,  -105.0, -113.0, -124.0],
                "capex":              [-105.0, -110.0, -118.0, -128.0],
            },
        },
    }
    entry = demo_db[ticker]
    df = pd.DataFrame(entry["data"], index=entry["years"]).T
    # Generate realistic raw numeric values for Benford's Law testing
    raw_nums = []
    for col in df.columns:
        for val in df[col].dropna().values:
            if abs(val) > 0:
                raw_nums.append(abs(float(val)))
    # Add realistic sub-ledger / footnote figures so N >= 80 for meaningful Benford KS
    rng = np.random.default_rng(42 if ticker != "APEXAUTO.DEMO" else 99)
    if ticker == "APEXAUTO.DEMO":
        # Deliberately slightly elevated digits 5-8 to demonstrate a subtle Benford watch signal
        extra = rng.uniform(12.0, 890.0, size=65).tolist()
    else:
        # Log-uniform (naturally Benford-compliant)
        extra = (10 ** rng.uniform(1.0, 3.5, size=65)).tolist()
    raw_nums.extend(extra)

    return {
        "meta": entry["meta"],
        "financials_cr": df,  # rows = standardized metrics, cols = years ascending
        "raw_statement_numbers": raw_nums,
        "data_quality_notes": [],
        "raw_tables": {
            "income_stmt": df.loc[[k for k in INCOME_MAP if k in df.index]],
            "balance_sheet": df.loc[[k for k in BALANCE_MAP if k in df.index]],
            "cashflow": df.loc[[k for k in CASHFLOW_MAP if k in df.index]],
        },
    }


def fetch_company_data(ticker: str, use_cache: bool = True, cache_ttl_hours: int = 24) -> Dict:
    """
    Fetch standardized annual financial statements (in INR Crores) for an NSE ticker.
    Falls back gracefully and tracks every missing line item transparently.
    """
    ticker = ticker.strip().upper()
    if ticker.endswith(".DEMO"):
        return _build_demo_company(ticker)

    cache_path = os.path.join(CACHE_DIR, f"{ticker.replace('.', '_')}.json")
    if use_cache and os.path.exists(cache_path):
        age_hours = (time.time() - os.path.getmtime(cache_path)) / 3600.0
        if age_hours < cache_ttl_hours:
            try:
                with open(cache_path, "r") as f:
                    cached = json.load(f)
                cached["financials_cr"] = pd.DataFrame(cached["financials_cr"])
                cached["raw_tables"] = {k: pd.DataFrame(v) for k, v in cached["raw_tables"].items()}
                return cached
            except Exception:
                pass

    if yf is None:
        raise RuntimeError("yfinance is not installed. Run `pip install yfinance` or use Demo Mode.")

    tk = yf.Ticker(ticker)
    info = {}
    try:
        info = tk.info or {}
    except Exception:
        info = {}

    inc = tk.income_stmt
    bs = tk.balance_sheet
    cf = tk.cashflow

    if (inc is None or inc.empty) and (bs is None or bs.empty):
        raise ValueError(
            f"No financial statements returned by Yahoo Finance for '{ticker}'. "
            "Check that the NSE ticker ends with '.NS' (e.g., TATASTEEL.NS) or try Demo Mode."
        )

    # Identify common fiscal year columns sorted oldest -> newest
    all_cols = set()
    for df in (inc, bs, cf):
        if df is not None and not df.empty:
            all_cols.update(list(df.columns))
    sorted_cols = sorted(all_cols)
    # Keep up to the most recent 4 annual periods
    sorted_cols = sorted_cols[-4:]
    year_labels = [
        f"FY{c.year}" if hasattr(c, "year") else str(c)[:10] for c in sorted_cols
    ]

    # Convert INR raw units to INR Crores (1 Crore = 1e7)
    scale = 1e7
    records = {}
    notes = []

    def populate(mapping: Dict[str, List[str]], src_df: pd.DataFrame):
        for std_key, candidates in mapping.items():
            vals = []
            for col in sorted_cols:
                v = _extract_row(src_df, candidates, col)
                vals.append(v / scale if v is not None else np.nan)
            records[std_key] = vals

    populate(INCOME_MAP, inc)
    populate(BALANCE_MAP, bs)
    populate(CASHFLOW_MAP, cf)

    df_std = pd.DataFrame(records, index=year_labels).T

    # Derive helpful identities ONLY when exact components exist (never fabricate)
    # 1. Depreciation fallback from Cash Flow if missing on Income Statement
    if df_std.loc["depreciation"].isna().all() and not df_std.loc["depreciation_cf"].isna().all():
        df_std.loc["depreciation"] = df_std.loc["depreciation_cf"].abs()
        notes.append("Depreciation sourced from Cash Flow Statement (not separately reported on Income Statement).")

    # 2. Gross Profit = Revenue - COGS if missing
    if df_std.loc["gross_profit"].isna().any():
        calc_gp = df_std.loc["revenue"] - df_std.loc["cogs"]
        df_std.loc["gross_profit"] = df_std.loc["gross_profit"].fillna(calc_gp)

    # 3. EBITDA = EBIT + Depreciation if missing
    if df_std.loc["ebitda"].isna().any():
        calc_ebitda = df_std.loc["ebit"] + df_std.loc["depreciation"].abs()
        df_std.loc["ebitda"] = df_std.loc["ebitda"].fillna(calc_ebitda)

    # 4. Interest expense should be positive magnitude
    df_std.loc["interest_expense"] = df_std.loc["interest_expense"].abs()

    # 5. Total Debt = Current Debt + Long Term Debt if missing
    if df_std.loc["total_debt"].isna().any():
        calc_td = df_std.loc["current_debt"].fillna(0) + df_std.loc["long_term_debt"].fillna(0)
        both_missing = df_std.loc["current_debt"].isna() & df_std.loc["long_term_debt"].isna()
        calc_td[both_missing] = np.nan
        df_std.loc["total_debt"] = df_std.loc["total_debt"].fillna(calc_td)

    # Flag any remaining critical missing items
    critical_fields = ["revenue", "ebitda", "net_income", "cfo", "total_assets", "current_assets",
                       "current_liabilities", "total_liabilities", "total_equity", "receivables", "sga"]
    for f_key in critical_fields:
        if f_key in df_std.index and df_std.loc[f_key].isna().all():
            notes.append(f"Field '{f_key}' unavailable from Yahoo Finance; dependent sub-metrics will adjust transparently.")

    # Collect all non-zero raw numbers across all 3 statements for Benford's Law
    raw_nums = []
    for src_df in (inc, bs, cf):
        if src_df is not None and not src_df.empty:
            arr = pd.to_numeric(src_df.values.flatten(), errors="coerce")
            arr = arr[~np.isnan(arr)]
            arr = np.abs(arr[arr != 0])
            raw_nums.extend(arr.tolist())

    sector = info.get("sector", "Unknown")
    industry = info.get("industry", "Unknown")
    non_mfg_sectors = {"technology", "communication services", "financial services", "real estate"}
    is_mfg = str(sector).lower() not in non_mfg_sectors

    mkt_cap = _safe_float(info.get("marketCap"))
    meta = {
        "ticker": ticker,
        "name": info.get("longName") or info.get("shortName") or ticker,
        "sector": sector,
        "industry": industry,
        "market_cap_cr": round(mkt_cap / scale, 2) if mkt_cap else None,
        "current_price": _safe_float(info.get("currentPrice") or info.get("regularMarketPrice")),
        "currency": info.get("currency", "INR"),
        "is_manufacturing": is_mfg,
        "source": "Yahoo Finance Live API (yfinance)",
    }

    result = {
        "meta": meta,
        "financials_cr": df_std,
        "raw_statement_numbers": raw_nums,
        "data_quality_notes": notes,
        "raw_tables": {
            "income_stmt": df_std.loc[[k for k in INCOME_MAP if k in df_std.index]],
            "balance_sheet": df_std.loc[[k for k in BALANCE_MAP if k in df_std.index]],
            "cashflow": df_std.loc[[k for k in CASHFLOW_MAP if k in df_std.index]],
        },
    }

    # Save to local cache
    try:
        serializable = {
            "meta": meta,
            "financials_cr": df_std.to_dict(),
            "raw_statement_numbers": raw_nums,
            "data_quality_notes": notes,
            "raw_tables": {k: v.to_dict() for k, v in result["raw_tables"].items()},
        }
        with open(cache_path, "w") as f:
            json.dump(serializable, f)
    except Exception:
        pass

    return result

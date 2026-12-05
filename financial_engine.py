"""
financial_engine.py
Module 1: Cash Flow & Real Liquidity + Core Operating Metrics
All calculations are 100% deterministic and audited against course formulas.
"""

import math
from typing import Dict, Optional
import numpy as np
import pandas as pd


def _val(df: pd.DataFrame, row: str, col: str) -> Optional[float]:
    if row not in df.index or col not in df.columns:
        return None
    v = df.loc[row, col]
    if pd.isna(v) or math.isinf(float(v)):
        return None
    return float(v)


def _div(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den == 0:
        return None
    return num / den


def compute_module1_liquidity(
    df: pd.DataFrame,
    tacr_weights: Optional[Dict[str, float]] = None,
) -> Dict:
    """
    Computes multi-year Module 1 (Cash Flow & Real Liquidity) metrics.
    Default TACR weights match course JPMorgan Credit Risk framework:
      Cash & Marketable Sec = 1.00, Receivables = 0.80, Inventory = 0.40
    """
    if tacr_weights is None:
        tacr_weights = {"cash": 1.00, "receivables": 0.80, "inventory": 0.40}

    years = list(df.columns)
    rows = []

    for yr in years:
        rev = _val(df, "revenue", yr)
        cogs = _val(df, "cogs", yr)
        ebitda = _val(df, "ebitda", yr)
        ni = _val(df, "net_income", yr)
        cfo = _val(df, "cfo", yr)
        ca = _val(df, "current_assets", yr)
        cl = _val(df, "current_liabilities", yr)
        cash = _val(df, "cash", yr)
        sti = _val(df, "short_term_investments", yr) or 0.0
        rec = _val(df, "receivables", yr)
        inv = _val(df, "inventory", yr)
        pay = _val(df, "payables", yr)

        # Current Ratio
        current_ratio = _div(ca, cl)

        # Net Working Capital & Working Capital Days
        nwc = (ca - cl) if (ca is not None and cl is not None) else None
        wc_days = (_div(nwc, rev) * 365.0) if (nwc is not None and rev) else None

        # CCC components: DSO + DIO - DPO
        dso = (_div(rec, rev) * 365.0) if (rec is not None and rev) else None
        dio = (_div(inv, cogs) * 365.0) if (inv is not None and cogs) else None
        dpo = (_div(pay, cogs) * 365.0) if (pay is not None and cogs) else None
        if dso is not None and dio is not None and dpo is not None:
            ccc = dso + dio - dpo
        elif dso is not None and dpo is not None:
            ccc = dso - dpo  # service firms without inventory
        else:
            ccc = None

        # Operating Cash Flow Ratio = CFO / Current Liabilities
        ocf_ratio = _div(cfo, cl)

        # Cash Conversion Efficiency (CCE) = (CFO / EBITDA) * 100
        cce_pct = (_div(cfo, ebitda) * 100.0) if (cfo is not None and ebitda and ebitda > 0) else None

        # CFO to PAT ratio
        cfo_to_pat = _div(cfo, ni) if (cfo is not None and ni and ni > 0) else None

        # Time-Adjusted Current Ratio (TACR)
        if cl and cl > 0 and (cash is not None or rec is not None or inv is not None):
            adj_ca = (
                tacr_weights["cash"] * (cash or 0.0)
                + tacr_weights["receivables"] * (rec or 0.0)
                + tacr_weights["inventory"] * (inv or 0.0)
            )
            tacr = adj_ca / cl
        else:
            tacr = None

        # Defensive Interval Ratio (DIR) = (Cash + STI + Receivables) / (Daily Cash OpEx)
        # Cash OpEx proxy = Revenue - EBITDA (if positive)
        cash_opex = (rev - ebitda) if (rev is not None and ebitda is not None and rev > ebitda) else cogs
        defensive_assets = None
        if cash is not None or rec is not None:
            # Note: Yahoo's Cash Cash Equivalents & STI already includes STI when present
            defensive_assets = (cash or 0.0) + (rec or 0.0)
        if defensive_assets is not None and cash_opex and cash_opex > 0:
            daily_cash_exp = cash_opex / 365.0
            dir_days = defensive_assets / daily_cash_exp
        else:
            dir_days = None

        # Margins & Growth
        ebitda_margin_pct = (_div(ebitda, rev) * 100.0) if (ebitda is not None and rev) else None
        net_margin_pct = (_div(ni, rev) * 100.0) if (ni is not None and rev) else None

        rows.append({
            "Year": yr,
            "Revenue_Cr": rev,
            "EBITDA_Cr": ebitda,
            "PAT_Cr": ni,
            "CFO_Cr": cfo,
            "Current_Ratio": current_ratio,
            "TACR": tacr,
            "OCF_Ratio": ocf_ratio,
            "CCE_Pct": cce_pct,
            "CFO_to_PAT": cfo_to_pat,
            "WC_Days": wc_days,
            "DSO_Days": dso,
            "DIO_Days": dio,
            "DPO_Days": dpo,
            "CCC_Days": ccc,
            "DIR_Days": dir_days,
            "EBITDA_Margin_Pct": ebitda_margin_pct,
            "Net_Margin_Pct": net_margin_pct,
        })

    res_df = pd.DataFrame(rows).set_index("Year")

    # Compute YoY growth for latest year
    latest = res_df.iloc[-1].to_dict()
    prev = res_df.iloc[-2].to_dict() if len(res_df) >= 2 else {}

    def pct_chg(curr, old):
        if curr is None or old is None or pd.isna(curr) or pd.isna(old) or old == 0:
            return None
        return ((curr - old) / abs(old)) * 100.0

    yoy = {
        "revenue_growth_pct": pct_chg(latest.get("Revenue_Cr"), prev.get("Revenue_Cr")),
        "ebitda_growth_pct": pct_chg(latest.get("EBITDA_Cr"), prev.get("EBITDA_Cr")),
        "cfo_growth_pct": pct_chg(latest.get("CFO_Cr"), prev.get("CFO_Cr")),
        "wc_days_change": (
            (latest["WC_Days"] - prev["WC_Days"])
            if (pd.notna(latest.get("WC_Days")) and pd.notna(prev.get("WC_Days")))
            else None
        ),
        "dso_change": (
            (latest["DSO_Days"] - prev["DSO_Days"])
            if (pd.notna(latest.get("DSO_Days")) and pd.notna(prev.get("DSO_Days")))
            else None
        ),
    }

    return {
        "table": res_df,
        "latest": {k: (None if pd.isna(v) else float(v)) for k, v in latest.items()},
        "yoy": yoy,
    }

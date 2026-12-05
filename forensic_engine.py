"""
forensic_engine.py
Module 2: Earnings Quality & Forensic Analytics
  - Sloan Ratio (TATA), Balance-Sheet & Cash-Flow Accrual Ratios
  - Beneish M-Score (8-variable)
  - Montier C-Score (0-6)
  - Benford's Law First-Digit Analysis & KS Statistic
Module 3: Solvency & Financial Distress
  - Debt-to-Equity, Interest Coverage, DSCR Proxy
  - Altman Z-Score (Manufacturing Z & Non-Manufacturing/Emerging Z'')
  - Ohlson O-Score & Logit Default Probability
  - Springate S-Score & Zmijewski X-Score
"""

import math
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.stats import norm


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


def compute_benford_analysis(numbers: List[float]) -> Dict:
    """
    Benford's Law First-Digit test + Kolmogorov-Smirnov (KS) statistic.
    Cutoff = 1.36 / sqrt(N) at alpha = 0.05 (matches course slides & Benford law.xlsx).
    """
    leading_digits = []
    for x in numbers:
        if x is None or pd.isna(x) or x == 0:
            continue
        s = f"{abs(float(x)):.10e}"
        d = int(s[0])
        if 1 <= d <= 9:
            leading_digits.append(d)

    n = len(leading_digits)
    if n < 15:
        return {
            "n_observations": n,
            "ks_stat": None,
            "cutoff_5pct": None,
            "anomaly_flagged": False,
            "status": "Insufficient Data (N < 15)",
            "table": pd.DataFrame(),
        }

    counts = pd.Series(leading_digits).value_counts().reindex(range(1, 10), fill_value=0)
    actual = counts / n
    expected = pd.Series({d: math.log10(1.0 + 1.0 / d) for d in range(1, 10)})
    diff = actual - expected
    cum_diff = diff.cumsum().abs()

    ks_stat = float(cum_diff.max())
    cutoff = 1.36 / math.sqrt(n)
    flagged = ks_stat > cutoff

    table = pd.DataFrame({
        "Digit": list(range(1, 10)),
        "Count": counts.values,
        "Actual_Pct": (actual.values * 100.0).round(2),
        "Expected_Pct": (expected.values * 100.0).round(2),
        "Diff_Pct": (diff.values * 100.0).round(2),
        "Abs_Cum_Diff": cum_diff.values.round(4),
    })

    return {
        "n_observations": n,
        "ks_stat": round(ks_stat, 4),
        "cutoff_5pct": round(cutoff, 4),
        "anomaly_flagged": flagged,
        "status": "Anomaly Flagged (KS > Cutoff)" if flagged else "Conforms to Benford's Law",
        "table": table,
    }


def compute_module2_forensics(df: pd.DataFrame, raw_numbers: List[float]) -> Dict:
    """
    Computes Module 2 (Earnings Quality & Forensic Analytics) for the latest period
    plus multi-year accrual trends.
    """
    years = list(df.columns)
    notes = []

    # --- 1. Multi-year Accruals (Sloan, BS-based, CF-based) ---
    accrual_rows = []
    for i, yr in enumerate(years):
        ni = _val(df, "net_income", yr)
        cfo = _val(df, "cfo", yr)
        cfi = _val(df, "cfi", yr)
        ta = _val(df, "total_assets", yr)
        cash = _val(df, "cash", yr) or 0.0
        tl = _val(df, "total_liabilities", yr)
        td = _val(df, "total_debt", yr) or 0.0

        # Net Operating Assets (NOA) = (TA - Cash) - (TL - Total Debt)
        noa = ((ta - cash) - (tl - td)) if (ta is not None and tl is not None) else None

        if i > 0:
            prev_yr = years[i - 1]
            ta_prev = _val(df, "total_assets", prev_yr)
            cash_prev = _val(df, "cash", prev_yr) or 0.0
            tl_prev = _val(df, "total_liabilities", prev_yr)
            td_prev = _val(df, "total_debt", prev_yr) or 0.0
            noa_prev = ((ta_prev - cash_prev) - (tl_prev - td_prev)) if (ta_prev is not None and tl_prev is not None) else None

            avg_ta = ((ta + ta_prev) / 2.0) if (ta is not None and ta_prev is not None) else ta
            avg_noa = ((noa + noa_prev) / 2.0) if (noa is not None and noa_prev is not None) else None

            sloan_pct = (_div(ni - cfo, avg_ta) * 100.0) if (ni is not None and cfo is not None and avg_ta) else None
            bs_accrual_pct = (_div(noa - noa_prev, avg_noa) * 100.0) if (noa is not None and noa_prev is not None and avg_noa) else None
            cf_accrual_pct = (_div(ni - (cfo + cfi), avg_noa) * 100.0) if (ni is not None and cfo is not None and cfi is not None and avg_noa) else None
        else:
            sloan_pct = (_div(ni - cfo, ta) * 100.0) if (ni is not None and cfo is not None and ta) else None
            bs_accrual_pct = None
            cf_accrual_pct = None

        accrual_rows.append({
            "Year": yr,
            "NOA_Cr": noa,
            "Sloan_Ratio_Pct": sloan_pct,
            "BS_Accrual_Ratio_Pct": bs_accrual_pct,
            "CF_Accrual_Ratio_Pct": cf_accrual_pct,
        })

    accrual_df = pd.DataFrame(accrual_rows).set_index("Year")
    latest_accruals = {k: (None if pd.isna(v) else float(v)) for k, v in accrual_df.iloc[-1].to_dict().items()}

    # --- 2. Beneish M-Score (Latest vs Prior Year) ---
    beneish = {"m_score": None, "status": "Insufficient Data", "components": {}}
    if len(years) >= 2:
        t, t1 = years[-1], years[-2]
        s_t, s_1 = _val(df, "revenue", t), _val(df, "revenue", t1)
        rec_t, rec_1 = _val(df, "receivables", t), _val(df, "receivables", t1)
        cogs_t, cogs_1 = _val(df, "cogs", t), _val(df, "cogs", t1)
        ca_t, ca_1 = _val(df, "current_assets", t), _val(df, "current_assets", t1)
        ppe_t, ppe_1 = _val(df, "ppe_net", t), _val(df, "ppe_net", t1)
        ta_t, ta_1 = _val(df, "total_assets", t), _val(df, "total_assets", t1)
        dep_t, dep_1 = _val(df, "depreciation", t), _val(df, "depreciation", t1)
        sga_t, sga_1 = _val(df, "sga", t), _val(df, "sga", t1)
        cl_t, cl_1 = _val(df, "current_liabilities", t), _val(df, "current_liabilities", t1)
        ltd_t, ltd_1 = _val(df, "long_term_debt", t) or 0.0, _val(df, "long_term_debt", t1) or 0.0
        ni_t, cfo_t = _val(df, "net_income", t), _val(df, "cfo", t)

        dsri = _div(_div(rec_t, s_t), _div(rec_1, s_1))
        gm_t = _div(s_t - cogs_t, s_t) if (s_t and cogs_t is not None) else None
        gm_1 = _div(s_1 - cogs_1, s_1) if (s_1 and cogs_1 is not None) else None
        gmi = _div(gm_1, gm_t)

        aq_t = (1.0 - _div((ca_t or 0.0) + (ppe_t or 0.0), ta_t)) if ta_t else None
        aq_1 = (1.0 - _div((ca_1 or 0.0) + (ppe_1 or 0.0), ta_1)) if ta_1 else None
        aqi = _div(aq_t, aq_1) if (aq_t is not None and aq_1 is not None and aq_1 != 0) else 1.0

        sgi = _div(s_t, s_1)

        dep_rate_t = _div(dep_t, (ppe_t or 0.0) + (dep_t or 0.0)) if dep_t is not None else None
        dep_rate_1 = _div(dep_1, (ppe_1 or 0.0) + (dep_1 or 0.0)) if dep_1 is not None else None
        depi = _div(dep_rate_1, dep_rate_t) if (dep_rate_1 and dep_rate_t) else 1.0

        if sga_t is not None and sga_1 is not None and s_t and s_1:
            sgai = _div(_div(sga_t, s_t), _div(sga_1, s_1))
        else:
            sgai = 1.0
            notes.append("SGAI defaulted to 1.0 (neutral) because SG&A was not separately reported.")

        lev_t = _div((cl_t or 0.0) + ltd_t, ta_t) if (cl_t is not None and ta_t) else None
        lev_1 = _div((cl_1 or 0.0) + ltd_1, ta_1) if (cl_1 is not None and ta_1) else None
        lvgi = _div(lev_t, lev_1) if (lev_t and lev_1) else 1.0

        tata = _div(ni_t - cfo_t, ta_t) if (ni_t is not None and cfo_t is not None and ta_t) else None

        comps = {
            "DSRI": dsri if dsri is not None else 1.0,
            "GMI": gmi if gmi is not None else 1.0,
            "AQI": aqi,
            "SGI": sgi if sgi is not None else 1.0,
            "DEPI": depi,
            "SGAI": sgai,
            "LVGI": lvgi,
            "TATA": tata if tata is not None else 0.0,
        }
        if dsri is None:
            notes.append("DSRI defaulted to 1.0 (neutral) due to missing Receivables.")
        if gmi is None:
            notes.append("GMI defaulted to 1.0 (neutral) due to missing COGS.")

        m_score = (
            -4.84
            + 0.92 * comps["DSRI"]
            + 0.528 * comps["GMI"]
            + 0.404 * comps["AQI"]
            + 0.892 * comps["SGI"]
            + 0.115 * comps["DEPI"]
            - 0.172 * comps["SGAI"]
            + 4.679 * comps["TATA"]
            - 0.327 * comps["LVGI"]
        )
        beneish = {
            "m_score": round(m_score, 3),
            "cutoff": -2.22,
            "status": "Likely Manipulator (M > -2.22)" if m_score > -2.22 else "Unlikely Manipulator (M <= -2.22)",
            "components": {k: round(v, 4) for k, v in comps.items()},
        }

    # --- 3. Montier C-Score (0 to 6) ---
    montier = {"c_score": None, "max_score": 6, "checks": []}
    if len(years) >= 2:
        t, t1 = years[-1], years[-2]
        checks = []

        # 1. Growing divergence between NI and CFO
        ni_t, ni_1 = _val(df, "net_income", t), _val(df, "net_income", t1)
        cfo_t, cfo_1 = _val(df, "cfo", t), _val(df, "cfo", t1)
        c1 = int(
            ni_t is not None and cfo_t is not None and ni_1 is not None and cfo_1 is not None
            and (ni_t - cfo_t) > (ni_1 - cfo_1) and ni_t > cfo_t
        )
        checks.append(("1. Growing NI vs. CFO Divergence", c1))

        # 2. Increasing Receivable Days (DSO)
        s_t, s_1 = _val(df, "revenue", t), _val(df, "revenue", t1)
        rec_t, rec_1 = _val(df, "receivables", t), _val(df, "receivables", t1)
        dso_t = _div(rec_t, s_t) * 365 if (rec_t is not None and s_t) else None
        dso_1 = _div(rec_1, s_1) * 365 if (rec_1 is not None and s_1) else None
        c2 = int(dso_t is not None and dso_1 is not None and dso_t > dso_1)
        checks.append(("2. Increasing Receivable Days (DSO)", c2))

        # 3. Increasing Inventory Days (DIO)
        inv_t, inv_1 = _val(df, "inventory", t), _val(df, "inventory", t1)
        cogs_t, cogs_1 = _val(df, "cogs", t), _val(df, "cogs", t1)
        dio_t = _div(inv_t, cogs_t) * 365 if (inv_t is not None and cogs_t) else None
        dio_1 = _div(inv_1, cogs_1) * 365 if (inv_1 is not None and cogs_1) else None
        c3 = int(dio_t is not None and dio_1 is not None and dio_t > dio_1)
        checks.append(("3. Increasing Inventory Days (DIO)", c3))

        # 4. Increasing Other Current Assets / Sales
        ca_t, ca_1 = _val(df, "current_assets", t), _val(df, "current_assets", t1)
        cash_t, cash_1 = _val(df, "cash", t) or 0.0, _val(df, "cash", t1) or 0.0
        oca_t = (ca_t - cash_t - (rec_t or 0.0) - (inv_t or 0.0)) if ca_t is not None else None
        oca_1 = (ca_1 - cash_1 - (rec_1 or 0.0) - (inv_1 or 0.0)) if ca_1 is not None else None
        c4 = int(
            oca_t is not None and oca_1 is not None and s_t and s_1
            and (oca_t / s_t) > (oca_1 / s_1)
        )
        checks.append(("4. Rising Other Current Assets / Sales", c4))

        # 5. Declining Depreciation relative to Gross Fixed Assets (PPE + Dep)
        dep_t, dep_1 = _val(df, "depreciation", t), _val(df, "depreciation", t1)
        ppe_t, ppe_1 = _val(df, "ppe_net", t), _val(df, "ppe_net", t1)
        dr_t = _div(dep_t, (ppe_t or 0.0) + (dep_t or 0.0)) if dep_t is not None else None
        dr_1 = _div(dep_1, (ppe_1 or 0.0) + (dep_1 or 0.0)) if dep_1 is not None else None
        c5 = int(dr_t is not None and dr_1 is not None and dr_t < dr_1)
        checks.append(("5. Declining Depreciation Rate", c5))

        # 6. Total Asset Growth > 10%
        ta_t, ta_1 = _val(df, "total_assets", t), _val(df, "total_assets", t1)
        c6 = int(ta_t is not None and ta_1 and ((ta_t - ta_1) / ta_1) > 0.10)
        checks.append(("6. Total Asset Growth > 10%", c6))

        montier = {
            "c_score": sum(pt for _, pt in checks),
            "max_score": 6,
            "checks": [{"Criterion": label, "Flag": pt} for label, pt in checks],
        }

    # --- 4. Benford's Law ---
    benford = compute_benford_analysis(raw_numbers)

    return {
        "accrual_table": accrual_df,
        "latest_accruals": latest_accruals,
        "beneish": beneish,
        "montier": montier,
        "benford": benford,
        "notes": notes,
    }


def compute_module3_distress(
    df: pd.DataFrame,
    meta: Dict,
    gnp_index: float = 185.0,
    is_manufacturing: Optional[bool] = None,
) -> Dict:
    """
    Computes Module 3 (Solvency & Financial Distress):
    - Debt-to-Equity, Interest Coverage, DSCR Proxy
    - Altman Z (Manufacturing) or Z'' (Non-Manufacturing / Emerging Markets)
    - Ohlson O-Score & Bankruptcy Probability
    - Springate S-Score
    - Zmijewski X-Score & Distress Probability
    """
    years = list(df.columns)
    t = years[-1]
    t1 = years[-2] if len(years) >= 2 else None
    mfg = meta.get("is_manufacturing", True) if is_manufacturing is None else is_manufacturing

    rev = _val(df, "revenue", t)
    ebitda = _val(df, "ebitda", t)
    ebit = _val(df, "ebit", t)
    ebt = _val(df, "ebt", t)
    ni = _val(df, "net_income", t)
    ni_prev = _val(df, "net_income", t1) if t1 else None
    int_exp = _val(df, "interest_expense", t)
    dep = _val(df, "depreciation", t) or 0.0
    cfo = _val(df, "cfo", t)

    ta = _val(df, "total_assets", t)
    ca = _val(df, "current_assets", t)
    cl = _val(df, "current_liabilities", t)
    tl = _val(df, "total_liabilities", t)
    td = _val(df, "total_debt", t)
    cd = _val(df, "current_debt", t) or 0.0
    eq = _val(df, "total_equity", t)
    re = _val(df, "retained_earnings", t)
    mkt_cap = meta.get("market_cap_cr")

    wc = (ca - cl) if (ca is not None and cl is not None) else None

    # --- Core Solvency Ratios (Multi-Year) ---
    solv_rows = []
    for yr in years:
        y_td = _val(df, "total_debt", yr)
        y_eq = _val(df, "total_equity", yr)
        y_ebit = _val(df, "ebit", yr)
        y_int = _val(df, "interest_expense", yr)
        y_cfo = _val(df, "cfo", yr)
        y_cd = _val(df, "current_debt", yr) or 0.0
        debt_service = (y_int or 0.0) + y_cd
        solv_rows.append({
            "Year": yr,
            "Total_Debt_Cr": y_td,
            "Total_Equity_Cr": y_eq,
            "Debt_to_Equity": _div(y_td, y_eq),
            "Interest_Coverage": _div(y_ebit, y_int) if (y_ebit is not None and y_int and y_int > 0) else None,
            "DSCR_Proxy": _div(y_cfo, debt_service) if (y_cfo is not None and debt_service > 0) else None,
        })
    solv_df = pd.DataFrame(solv_rows).set_index("Year")
    latest_solv = {k: (None if pd.isna(v) else float(v)) for k, v in solv_df.iloc[-1].to_dict().items()}

    # --- 1. Altman Z-Score ---
    altman = {"variant": "Z (Manufacturing)" if mfg else "Z'' (Non-Mfg / Emerging)", "score": None, "zone": "Insufficient Data"}
    if ta and ta > 0 and tl and tl > 0:
        x1 = (wc / ta) if wc is not None else 0.0
        x2 = (re / ta) if re is not None else 0.0
        x3 = (ebit / ta) if ebit is not None else 0.0
        x5 = (rev / ta) if rev is not None else 0.0

        if mfg and mkt_cap is not None:
            x4 = mkt_cap / tl
            z_val = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5
            zone = "Safe Zone" if z_val > 2.99 else ("Grey Zone" if z_val >= 1.81 else "Distress Zone")
            cutoffs = {"safe": 2.99, "distress": 1.81}
        else:
            x4 = (eq / tl) if eq is not None else 0.0
            z_val = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4
            zone = "Safe Zone" if z_val > 2.60 else ("Grey Zone" if z_val >= 1.10 else "Distress Zone")
            altman["variant"] = "Z'' (Non-Mfg / Emerging)"
            cutoffs = {"safe": 2.60, "distress": 1.10}

        altman.update({
            "score": round(z_val, 3),
            "zone": zone,
            "cutoffs": cutoffs,
            "components": {"X1_WC_TA": round(x1, 4), "X2_RE_TA": round(x2, 4), "X3_EBIT_TA": round(x3, 4), "X4_Eq_TL": round(x4, 4), "X5_Sales_TA": round(x5, 4)},
        })

    # --- 2. Ohlson O-Score ---
    ohlson = {"o_score": None, "default_prob_pct": None, "status": "Insufficient Data"}
    if ta and ta > 0 and tl and tl > 0 and ca and ca > 0 and cl is not None and ni is not None:
        size_term = math.log(max(ta / gnp_index, 1e-6))
        tl_ta = tl / ta
        wc_ta = (wc / ta) if wc is not None else 0.0
        cl_ca = cl / ca
        x_dummy = 1.0 if tl > ta else 0.0
        ni_ta = ni / ta
        ffo = ni + dep  # FFO = PAT + Depreciation & Amortisation
        ffo_tl = ffo / tl
        y_dummy = 1.0 if (ni < 0 and (ni_prev is not None and ni_prev < 0)) else 0.0
        if ni_prev is not None and (abs(ni) + abs(ni_prev)) > 0:
            chin = (ni - ni_prev) / (abs(ni) + abs(ni_prev))
        else:
            chin = 0.0

        o_val = (
            -1.32
            - 0.407 * size_term
            + 6.03 * tl_ta
            - 1.43 * wc_ta
            + 0.0757 * cl_ca
            - 1.72 * x_dummy
            - 2.37 * ni_ta
            - 1.83 * ffo_tl
            + 0.285 * y_dummy
            - 0.521 * chin
        )
        prob = math.exp(o_val) / (1.0 + math.exp(o_val))
        status = "High Distress Risk (P > 50%)" if prob > 0.50 else ("Moderate Watch (20%-50%)" if prob > 0.20 else "Low Distress Risk (<20%)")
        ohlson = {
            "o_score": round(o_val, 3),
            "default_prob_pct": round(prob * 100.0, 2),
            "status": status,
            "ffo_cr": round(ffo, 2),
            "ffo_to_tl_pct": round(ffo_tl * 100.0, 2),
        }

    # --- 3. Springate S-Score ---
    springate = {"s_score": None, "status": "Insufficient Data", "cutoff": 0.862}
    if ta and ta > 0 and cl and cl > 0 and ebit is not None and ebt is not None and rev is not None:
        a = (wc / ta) if wc is not None else 0.0
        b = ebit / ta
        c = ebt / cl
        d = rev / ta
        s_val = 1.03 * a + 3.07 * b + 0.66 * c + 0.40 * d
        springate = {
            "s_score": round(s_val, 3),
            "cutoff": 0.862,
            "status": "Stable (S >= 0.862)" if s_val >= 0.862 else "Financial Stress (S < 0.862)",
        }

    # --- 4. Zmijewski X-Score ---
    zmijewski = {"x_score": None, "distress_prob_pct": None, "status": "Insufficient Data"}
    if ta and ta > 0 and tl is not None and ca is not None and cl and cl > 0 and ni is not None:
        x_val = -4.336 - 4.513 * (ni / ta) + 5.679 * (tl / ta) + 0.004 * (ca / cl)
        z_prob = float(norm.cdf(x_val)) * 100.0
        zmijewski = {
            "x_score": round(x_val, 3),
            "distress_prob_pct": round(z_prob, 2),
            "status": "High Distress (X > 0)" if x_val > 0 else ("Watch (-1 < X <= 0)" if x_val > -1.0 else "Low Distress (X <= -1)"),
        }

    return {
        "solvency_table": solv_df,
        "latest_solvency": latest_solv,
        "altman": altman,
        "ohlson": ohlson,
        "springate": springate,
        "zmijewski": zmijewski,
    }

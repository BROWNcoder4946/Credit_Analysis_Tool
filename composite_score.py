"""
composite_score.py
Proprietary Metric: Credit Early-Warning & Integrity Score (CEWIS, 0-100)
  CEWIS = 0.40 * S_Distress + 0.35 * S_CashLiquidity + 0.25 * S_Forensic
          - Contradiction_Penalty - Governance_Penalty
Also computes Peer Group Anomaly Index across NSE sector peers.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, x)))


def _score_linear(val: Optional[float], bad: float, good: float, default: float = 50.0) -> float:
    """Maps a metric linearly from bad -> 0 and good -> 100."""
    if val is None or pd.isna(val):
        return default
    if good == bad:
        return default
    return _clip(((val - bad) / (good - bad)) * 100.0)


def compute_cewis(
    mod1: Dict,
    mod2: Dict,
    mod3: Dict,
    gov_inputs: Optional[Dict] = None,
) -> Dict:
    """
    Computes the proprietary Credit Early-Warning & Integrity Score (CEWIS, 0-100),
    cross-signal contradiction penalties, red flags, green lights, and credit verdict.
    """
    m1 = mod1["latest"]
    yoy = mod1["yoy"]
    acc = mod2["latest_accruals"]
    ben = mod2["beneish"]
    mon = mod2["montier"]
    benf = mod2["benford"]
    solv = mod3["latest_solvency"]
    alt = mod3["altman"]
    ohl = mod3["ohlson"]
    spr = mod3["springate"]
    zmi = mod3["zmijewski"]

    # --- Pillar 1: Solvency & Distress (40%) ---
    # Lower Ohlson P = better; higher Altman Z, Springate S, Interest Coverage = better
    s_ohl = _score_linear(ohl.get("default_prob_pct"), bad=65.0, good=5.0, default=55.0)
    z_cut = alt.get("cutoffs", {"safe": 2.99, "distress": 1.81})
    s_alt = _score_linear(alt.get("score"), bad=z_cut["distress"] * 0.7, good=z_cut["safe"] * 1.15, default=55.0)
    s_spr = _score_linear(spr.get("s_score"), bad=0.4, good=1.6, default=55.0)
    s_icr = _score_linear(solv.get("Interest_Coverage"), bad=1.5, good=8.0, default=60.0)
    s_zmi = _score_linear(zmi.get("x_score"), bad=0.5, good=-2.5, default=55.0)
    pillar_distress = round(0.30 * s_ohl + 0.25 * s_alt + 0.15 * s_spr + 0.15 * s_icr + 0.15 * s_zmi, 1)

    # --- Pillar 2: Cash Flow & Real Liquidity (35%) ---
    s_cce = _score_linear(m1.get("CCE_Pct"), bad=25.0, good=95.0, default=50.0)
    s_ocf = _score_linear(m1.get("OCF_Ratio"), bad=0.10, good=0.60, default=50.0)
    s_tacr = _score_linear(m1.get("TACR"), bad=0.80, good=1.60, default=55.0)
    s_wc = _score_linear(m1.get("WC_Days"), bad=110.0, good=25.0, default=55.0)
    pillar_liquidity = round(0.35 * s_cce + 0.30 * s_ocf + 0.20 * s_tacr + 0.15 * s_wc, 1)

    # --- Pillar 3: Earnings Quality & Forensic Integrity (25%) ---
    # Beneish M: <= -2.22 is clean (~85-100), > -1.78 is severe (<25)
    s_m = _score_linear(ben.get("m_score"), bad=-1.40, good=-2.60, default=60.0)
    # Montier C: 0-1 clean, 4-6 red flag
    s_c = _score_linear(mon.get("c_score"), bad=5.0, good=0.5, default=60.0)
    # Sloan Ratio: <= 5% good, >= 15% high risk
    sloan_abs = abs(acc["Sloan_Ratio_Pct"]) if acc.get("Sloan_Ratio_Pct") is not None else None
    s_sloan = _score_linear(sloan_abs, bad=16.0, good=3.0, default=60.0)
    # Benford KS penalty
    s_benf = 40.0 if benf.get("anomaly_flagged") else 90.0
    pillar_forensic = round(0.35 * s_m + 0.30 * s_c + 0.25 * s_sloan + 0.10 * s_benf, 1)

    base_score = 0.40 * pillar_distress + 0.35 * pillar_liquidity + 0.25 * pillar_forensic

    # --- Cross-Signal Contradiction Engine (Up to -15 pts) ---
    contradictions = []
    penalty = 0.0

    rev_g = yoy.get("revenue_growth_pct")
    cfo_g = yoy.get("cfo_growth_pct")
    dso_chg = yoy.get("dso_change")

    if rev_g is not None and cfo_g is not None and rev_g > 8.0 and cfo_g < -15.0:
        penalty += 6.0
        contradictions.append(
            f"Paper Growth Trap: Revenue grew {rev_g:.1f}% YoY while Operating Cash Flow fell {cfo_g:.1f}%."
        )

    if (m1.get("Current_Ratio") or 0) >= 1.5 and (m1.get("OCF_Ratio") is not None and m1["OCF_Ratio"] < 0.20):
        penalty += 5.0
        contradictions.append(
            f"Paper Liquidity Illusion: Current Ratio looks healthy ({m1['Current_Ratio']:.2f}x), "
            f"but OCF Ratio is weak ({m1['OCF_Ratio']:.2f}x)."
        )

    if (m1.get("CCE_Pct") is not None and m1["CCE_Pct"] < 40.0) and (dso_chg is not None and dso_chg > 10.0):
        penalty += 4.0
        contradictions.append(
            f"Working-Capital Cash Lockup: CCE dropped to {m1['CCE_Pct']:.1f}% alongside a +{dso_chg:.1f} day jump in Receivable Days."
        )

    if (ben.get("m_score") is not None and ben["m_score"] > -2.22) and (mon.get("c_score") is not None and mon["c_score"] >= 3):
        penalty += 4.0
        contradictions.append(
            f"Dual Forensic Alert: Both Beneish M-Score ({ben['m_score']:.2f}) and Montier C-Score ({mon['c_score']}/6) signal manipulation risk."
        )

    penalty = min(penalty, 15.0)

    # --- Optional Governance / Annual Report Supplement Penalty ---
    gov_penalty = 0.0
    gov_flags = []
    if gov_inputs:
        opinion = gov_inputs.get("audit_opinion", "Unqualified (Clean)")
        if "Qualified" in opinion:
            gov_penalty += 6.0
            gov_flags.append("Qualified Audit Opinion disclosed in Annual Report (-6 pts).")
        elif "Adverse" in opinion or "Disclaimer" in opinion:
            gov_penalty += 15.0
            gov_flags.append(f"{opinion} Audit Opinion — severe audit red flag (-15 pts).")

        pledge = float(gov_inputs.get("promoter_pledge_pct", 0.0))
        if pledge >= 30.0:
            gov_penalty += 5.0
            gov_flags.append(f"High Promoter Share Pledge ({pledge:.1f}%) increases refinance/control risk (-5 pts).")

        rpt_pct = float(gov_inputs.get("rpt_advances_pct_rev", 0.0))
        if rpt_pct >= 15.0:
            gov_penalty += 5.0
            gov_flags.append(f"Elevated Related-Party Advances ({rpt_pct:.1f}% of Revenue) (-5 pts).")

    final_cewis = round(_clip(base_score - penalty - gov_penalty), 1)

    # --- Verdict & Band ---
    if final_cewis >= 75:
        band, color = "Green — Creditworthy", "#16a34a"
        verdict = "APPROVE (Standard Terms & Routine Monitoring)"
    elif final_cewis >= 55:
        band, color = "Amber — Moderate Risk", "#d97706"
        verdict = "CONDITIONAL APPROVE (Tighten WC Covenants & Receivables Ageing Audit)"
    elif final_cewis >= 35:
        band, color = "Orange — Elevated Risk", "#ea580c"
        verdict = "WATCHLIST / HOLD (Require Forensic Due Diligence & Higher Collateral)"
    else:
        band, color = "Red — High Default / Forensic Risk", "#dc2626"
        verdict = "DECLINE / DOWNGRADE EXPOSURE"

    # --- Automated Top Red Flags & Green Lights ---
    red_flags = list(contradictions) + list(gov_flags)
    green_lights = []

    if m1.get("CCE_Pct") is not None:
        if m1["CCE_Pct"] < 40:
            red_flags.append(f"Weak Cash Conversion Efficiency ({m1['CCE_Pct']:.1f}% < 40% threshold).")
        elif m1["CCE_Pct"] >= 80:
            green_lights.append(f"Strong Cash Conversion Efficiency ({m1['CCE_Pct']:.1f}% of EBITDA converted to cash).")

    if ben.get("m_score") is not None:
        if ben["m_score"] > -2.22:
            red_flags.append(f"Beneish M-Score ({ben['m_score']:.2f}) exceeds -2.22 manipulation cutoff.")
        else:
            green_lights.append(f"Clean Beneish M-Score ({ben['m_score']:.2f} <= -2.22 cutoff).")

    if ohl.get("default_prob_pct") is not None:
        if ohl["default_prob_pct"] > 50:
            red_flags.append(f"Ohlson O-Score implies elevated default probability ({ohl['default_prob_pct']:.1f}%).")
        elif ohl["default_prob_pct"] < 15:
            green_lights.append(f"Low Ohlson O-Score distress probability ({ohl['default_prob_pct']:.1f}%).")

    if alt.get("zone") == "Safe Zone":
        green_lights.append(f"Altman {alt['variant']} in Safe Zone ({alt['score']:.2f}).")
    elif alt.get("zone") == "Distress Zone":
        red_flags.append(f"Altman {alt['variant']} in Distress Zone ({alt['score']:.2f}).")

    if benf.get("anomaly_flagged"):
        red_flags.append(f"Benford's Law KS ({benf['ks_stat']}) exceeds 5% cutoff ({benf['cutoff_5pct']}).")

    return {
        "cewis": final_cewis,
        "base_score": round(base_score, 1),
        "band": band,
        "color": color,
        "verdict": verdict,
        "pillars": {
            "Solvency & Distress (40%)": pillar_distress,
            "Cash & Real Liquidity (35%)": pillar_liquidity,
            "Forensic & Earnings Quality (25%)": pillar_forensic,
        },
        "contradiction_penalty": round(penalty, 1),
        "governance_penalty": round(gov_penalty, 1),
        "contradictions": contradictions,
        "red_flags": red_flags[:6],
        "green_lights": green_lights[:5],
    }


def compute_peer_comparison(target_bundle: Dict, peer_bundles: List[Dict]) -> Dict:
    """
    Builds a side-by-side peer comparison table and computes the Peer Group Anomaly Index
    (Z-score distance of the target company relative to sector peers).
    """
    all_bundles = [target_bundle] + peer_bundles
    rows = []
    for b in all_bundles:
        m1 = b["mod1"]["latest"]
        m2 = b["mod2"]
        m3 = b["mod3"]
        c = b["cewis"]
        rows.append({
            "Company": b["data"]["meta"]["name"],
            "Ticker": b["data"]["meta"]["ticker"],
            "CEWIS (0-100)": c["cewis"],
            "CCE (%)": m1.get("CCE_Pct"),
            "OCF Ratio": m1.get("OCF_Ratio"),
            "WC Days": m1.get("WC_Days"),
            "DSO Days": m1.get("DSO_Days"),
            "Debt/Equity": m3["latest_solvency"].get("Debt_to_Equity"),
            "Interest Cov": m3["latest_solvency"].get("Interest_Coverage"),
            "Beneish M": m2["beneish"].get("m_score"),
            "Montier C": m2["montier"].get("c_score"),
            "Ohlson Prob (%)": m3["ohlson"].get("default_prob_pct"),
            "Altman Z": m3["altman"].get("score"),
        })

    peer_df = pd.DataFrame(rows).set_index("Ticker")

    # Peer Group Anomaly Index: average signed risk Z-score vs peers
    # Higher = more anomalous/riskier than sector peers
    anomalies = {}
    if len(peer_bundles) >= 2:
        peers_only = peer_df.iloc[1:]
        target_row = peer_df.iloc[0]
        # (metric, higher_is_riskier)
        check_specs = [
            ("CCE (%)", False),
            ("OCF Ratio", False),
            ("WC Days", True),
            ("Debt/Equity", True),
            ("Beneish M", True),
            ("Ohlson Prob (%)", True),
        ]
        z_list = []
        for col, higher_risk in check_specs:
            p_vals = pd.to_numeric(peers_only[col], errors="coerce").dropna()
            t_val = target_row[col]
            if len(p_vals) >= 2 and pd.notna(t_val):
                std = float(p_vals.std(ddof=1))
                mean = float(p_vals.mean())
                if std > 1e-6:
                    z = (float(t_val) - mean) / std
                    signed_risk_z = z if higher_risk else -z
                    anomalies[col] = round(signed_risk_z, 2)
                    z_list.append(signed_risk_z)
        anomaly_index = round(float(np.mean(z_list)), 2) if z_list else 0.0
    else:
        anomaly_index = 0.0

    anomaly_status = (
        "Severe Negative Outlier vs. Peers" if anomaly_index >= 1.5
        else ("Moderate Negative Outlier" if anomaly_index >= 0.75
              else ("In-Line / Stronger than Peers" if anomaly_index <= 0.25 else "Mild Divergence"))
    )

    return {
        "table": peer_df,
        "peer_anomaly_index": anomaly_index,
        "anomaly_status": anomaly_status,
        "metric_z_scores": anomalies,
    }

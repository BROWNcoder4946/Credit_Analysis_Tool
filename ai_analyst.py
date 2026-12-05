"""
ai_analyst.py
Gemini API Integration Layer (using official google-genai SDK) for CreditLens AI.
- Strict Separation of Math & Reasoning: receives verified JSON payload from Python engines.
- Produces comprehensive, decision-oriented AI Interpretation Statements for:
    1. Executive Credit Decision Memo
    2. Module 1 (Cash Flow & Real Liquidity)
    3. Module 2 (Earnings Quality & Forensic Analytics)
    4. Module 3 (Solvency & Financial Distress)
    5. Peer Benchmarking & Anomaly Commentary
    6. Interactive Credit Analyst Copilot
- Includes transparent Prompt & Verification Log + Deterministic Offline Fallback.
"""

import json
import os
from typing import Dict, List, Optional, Tuple

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    genai = None
    types = None
    GENAI_AVAILABLE = False

SYSTEM_INSTRUCTION = """You are a Senior Commercial Banking & Corporate Credit Risk Officer (JPMorgan / HDFC Bank caliber) specializing in Financial Statement Analysis and Forensic Auditing.
Rules you MUST strictly follow:
1. NEVER invent, guess, or recalculate numbers. Cite ONLY the exact metrics provided in the verified JSON payload.
2. Connect multiple signals (e.g., compare Current Ratio vs. OCF Ratio, Revenue growth vs. CFO growth, Beneish M-Score vs. Montier C-Score, Altman Z vs. Ohlson O).
3. Explicitly call out contradictions between paper accounting profitability/liquidity and real cash generation.
4. Keep every interpretation sharp, structured, and directly tied to a banking credit decision (Approve / Conditional Approve with specific covenants / Watchlist / Decline).
5. Use clear Markdown headings/bullets and INR Crores (₹ Cr) where currency applies."""


def build_verified_payload(target_bundle: Dict, peer_result: Optional[Dict] = None) -> Dict:
    """Packages deterministic Python calculations into a clean, auditable JSON payload."""
    meta = target_bundle["data"]["meta"]
    mod1 = target_bundle["mod1"]
    mod2 = target_bundle["mod2"]
    mod3 = target_bundle["mod3"]
    cewis = target_bundle["cewis"]

    payload = {
        "company": meta,
        "cewis_summary": cewis,
        "module1_liquidity": {
            "latest": mod1["latest"],
            "yoy_trends": mod1["yoy"],
            "history": mod1["table"].round(2).replace({float("nan"): None}).to_dict(orient="index"),
        },
        "module2_forensics": {
            "latest_accruals": mod2["latest_accruals"],
            "beneish_m_score": mod2["beneish"],
            "montier_c_score": mod2["montier"],
            "benford_law": {
                k: v for k, v in mod2["benford"].items() if k != "table"
            },
            "data_notes": mod2["notes"],
        },
        "module3_distress": {
            "latest_solvency": mod3["latest_solvency"],
            "altman": mod3["altman"],
            "ohlson": mod3["ohlson"],
            "springate": mod3["springate"],
            "zmijewski": mod3["zmijewski"],
        },
        "data_quality_notes": target_bundle["data"]["data_quality_notes"],
    }

    if peer_result is not None and not peer_result["table"].empty:
        payload["peer_benchmarking"] = {
            "peer_anomaly_index": peer_result["peer_anomaly_index"],
            "anomaly_status": peer_result["anomaly_status"],
            "metric_z_scores": peer_result["metric_z_scores"],
            "comparison_table": peer_result["table"].round(2).replace({float("nan"): None}).to_dict(orient="index"),
        }

    return payload


def _call_gemini(
    prompt: str,
    api_key: Optional[str],
    model_name: str = "gemini-2.5-flash",
) -> Tuple[Optional[str], Optional[str]]:
    """Calls Gemini API via official google-genai Client. Returns (text, error_msg)."""
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return None, "No Gemini API key provided (running Deterministic Analyst Fallback)."
    if not GENAI_AVAILABLE:
        return None, "google-genai package not installed. Run `pip install google-genai`."

    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.25,
            ),
        )
        client.close()
        return response.text, None
    except Exception as exc:
        return None, f"Gemini API error ({type(exc).__name__}): {exc}"


def _fmt(v, suffix="", decimals=2):
    if v is None:
        return "N/A"
    return f"{v:.{decimals}f}{suffix}"


def _deterministic_fallback(section: str, payload: Dict) -> str:
    """High-clarity, deterministic credit interpretation when offline or without an API key."""
    co = payload["company"]["name"]
    c = payload["cewis_summary"]
    m1 = payload["module1_liquidity"]["latest"]
    yoy = payload["module1_liquidity"]["yoy_trends"]
    m2 = payload["module2_forensics"]
    m3 = payload["module3_distress"]

    if section == "executive":
        rf_text = "\n".join([f"- {r}" for r in c["red_flags"]]) or "- No major automated red flags triggered."
        gl_text = "\n".join([f"- {g}" for g in c["green_lights"]]) or "- Limited positive buffers detected."
        return f"""### Executive Credit Memo — {co} *(Deterministic Mode)*
**Credit Verdict:** **{c['verdict']}** | **CEWIS Score:** **{c['cewis']}/100** ({c['band']})

**1. Multi-Pillar Credit Synthesis**
- **Solvency & Distress Pillar (40%):** {c['pillars']['Solvency & Distress (40%)']}/100 — Altman {m3['altman']['variant']} = {_fmt(m3['altman'].get('score'))} ({m3['altman']['zone']}); Ohlson default probability = {_fmt(m3['ohlson'].get('default_prob_pct'), '%')}.
- **Cash & Real Liquidity Pillar (35%):** {c['pillars']['Cash & Real Liquidity (35%)']}/100 — CCE = {_fmt(m1.get('CCE_Pct'), '%')}, OCF Ratio = {_fmt(m1.get('OCF_Ratio'), 'x')}, TACR = {_fmt(m1.get('TACR'), 'x')}.
- **Forensic & Earnings Quality Pillar (25%):** {c['pillars']['Forensic & Earnings Quality (25%)']}/100 — Beneish M = {_fmt(m2['beneish_m_score'].get('m_score'))}, Montier C = {m2['montier_c_score'].get('c_score')}/6.
- **Contradiction / Governance Penalties:** -{c['contradiction_penalty']} pts (contradictions), -{c['governance_penalty']} pts (governance).

**2. Key Red Flags Requiring Action**
{rf_text}

**3. Credit Strengths / Buffers**
{gl_text}

**4. Recommended Banking Action**
- Tie any working-capital renewal to quarterly customer-wise receivables ageing, minimum CCE covenant (>65%), and inventory audit verification. *(Add your Gemini API key in the sidebar for deep LLM narrative synthesis.)*"""

    if section == "module1":
        return f"""### Module 1 Interpretation: Cash Flow & Real Liquidity *(Deterministic Mode)*
- **Paper vs. Real Liquidity:** Reported Current Ratio is **{_fmt(m1.get('Current_Ratio'), 'x')}**, while Time-Adjusted Current Ratio (TACR) adjusts to **{_fmt(m1.get('TACR'), 'x')}** after haircutting receivables (80%) and inventory (40%). Operating Cash Flow Ratio stands at **{_fmt(m1.get('OCF_Ratio'), 'x')}**.
- **EBITDA-to-Cash Conversion:** Cash Conversion Efficiency (CCE) is **{_fmt(m1.get('CCE_Pct'), '%')}** (Revenue YoY: {_fmt(yoy.get('revenue_growth_pct'), '%')}, CFO YoY: {_fmt(yoy.get('cfo_growth_pct'), '%')}). {'This indicates severe cash leakage into working capital.' if (m1.get('CCE_Pct') or 100) < 40 else 'Operating cash conversion is within acceptable/healthy banking thresholds.'}
- **Working Capital & Survival Runway:** Working Capital Days = **{_fmt(m1.get('WC_Days'), ' days', 1)}**, DSO = **{_fmt(m1.get('DSO_Days'), ' days', 1)}**, CCC = **{_fmt(m1.get('CCC_Days'), ' days', 1)}**, and Defensive Interval Ratio (DIR) = **{_fmt(m1.get('DIR_Days'), ' days', 1)}**."""

    if section == "module2":
        ben = m2["beneish_m_score"]
        mon = m2["montier_c_score"]
        acc = m2["latest_accruals"]
        bf = m2["benford_law"]
        return f"""### Module 2 Interpretation: Earnings Quality & Forensic Analytics *(Deterministic Mode)*
- **Accrual Quality:** Sloan Ratio (TATA) = **{_fmt(acc.get('Sloan_Ratio_Pct'), '%')}**, Balance-Sheet Accrual Ratio = **{_fmt(acc.get('BS_Accrual_Ratio_Pct'), '%')}**, Cash-Flow Accrual Ratio = **{_fmt(acc.get('CF_Accrual_Ratio_Pct'), '%')}**.
- **Manipulation Screening:** Beneish M-Score is **{_fmt(ben.get('m_score'))}** ({ben.get('status')}). Montier C-Score flagged **{mon.get('c_score')}/6** cooking-the-books indicators.
- **Digit Forensics (Benford's Law):** Across N={bf.get('n_observations')} statement figures, KS Statistic = **{_fmt(bf.get('ks_stat'), '', 4)}** vs. 5% cutoff **{_fmt(bf.get('cutoff_5pct'), '', 4)}** ({bf.get('status')})."""

    if section == "module3":
        s = m3["latest_solvency"]
        return f"""### Module 3 Interpretation: Solvency & Financial Distress *(Deterministic Mode)*
- **Leverage & Servicing Capacity:** Debt-to-Equity = **{_fmt(s.get('Debt_to_Equity'), 'x')}**, Interest Coverage = **{_fmt(s.get('Interest_Coverage'), 'x')}**, DSCR Proxy = **{_fmt(s.get('DSCR_Proxy'), 'x')}**.
- **Multi-Model Distress Consensus:**
  - Altman {m3['altman']['variant']}: **{_fmt(m3['altman'].get('score'))}** ({m3['altman']['zone']})
  - Ohlson O-Score: **{_fmt(m3['ohlson'].get('o_score'))}** → Implied Default Probability = **{_fmt(m3['ohlson'].get('default_prob_pct'), '%')}** ({m3['ohlson']['status']})
  - Springate S-Score: **{_fmt(m3['springate'].get('s_score'))}** ({m3['springate']['status']})
  - Zmijewski X-Score: **{_fmt(m3['zmijewski'].get('x_score'))}** → Distress Prob = **{_fmt(m3['zmijewski'].get('distress_prob_pct'), '%')}**"""

    if section == "peer":
        pb = payload.get("peer_benchmarking", {})
        return f"""### Peer Benchmarking & Anomaly Commentary *(Deterministic Mode)*
- **Peer Group Anomaly Index:** **{_fmt(pb.get('peer_anomaly_index'))} σ** — **{pb.get('anomaly_status', 'N/A')}**.
- **Metric Z-Scores (Positive = Higher Credit Risk vs. Peers):** {json.dumps(pb.get('metric_z_scores', {}))}.
- **Analyst Takeaway:** Focus credit committee review on any metric where the target exceeds +1.0σ risk distance relative to sector peers."""

    return "Deterministic fallback unavailable for this section."


def generate_section_interpretation(
    section: str,
    payload: Dict,
    api_key: Optional[str],
    model_name: str = "gemini-2.5-flash",
) -> Dict:
    """
    Generates a comprehensive AI interpretation for a specific dashboard section.
    Returns dict with keys: text, used_ai (bool), prompt_used, warning.
    """
    prompts = {
        "executive": f"""Using ONLY the verified financial & forensic JSON below, write a crisp **Executive Credit Decision Memo** (250-320 words) for a Senior Credit Committee:
1. **Credit Verdict & CEWIS Rationale** (state the exact CEWIS score, verdict, and dominant risk driver)
2. **Cross-Signal Contradictions** (explicitly connect paper metrics vs. cash/forensic signals)
3. **Recommended Credit Action & Covenants** (give 3 concrete, enforceable banking covenants or due-diligence conditions)
4. **Top 2 Questions for Borrower Management**

VERIFIED DATA:
{json.dumps(payload, indent=2)}""",

        "module1": f"""Using ONLY the verified Module 1 (Cash Flow & Real Liquidity) JSON below, write a **Comprehensive Credit Interpretation Statement** (180-240 words) structured into:
- **Liquidity Reality Check** (compare Current Ratio vs. TACR vs. OCF Ratio)
- **Cash Conversion & Working-Capital Dynamics** (interpret CCE, WC Days, DSO/DIO/CCC trends)
- **Survival Buffer & Credit Implication** (interpret DIR and state whether working-capital limits should be expanded, capped, or tightly monitored)

VERIFIED MODULE 1 DATA:
{json.dumps({'company': payload['company'], 'module1': payload['module1_liquidity'], 'contradictions': payload['cewis_summary']['contradictions']}, indent=2)}""",

        "module2": f"""Using ONLY the verified Module 2 (Earnings Quality & Forensic Analytics) JSON below, write a **Comprehensive Forensic Interpretation Statement** (180-240 words) structured into:
- **Accrual Quality & Cash Backing** (interpret Sloan Ratio, BS Accrual Ratio, and CF Accrual Ratio)
- **Manipulation Model Consensus** (interpret Beneish M-Score + top driving components like DSRI/SGI/TATA, and Montier C-Score flags)
- **Benford's Law & Audit Focus** (interpret KS vs. 5% cutoff and list the exact 2-3 accounts a credit/forensic auditor must inspect first)

VERIFIED MODULE 2 DATA:
{json.dumps({'company': payload['company'], 'module2': payload['module2_forensics']}, indent=2)}""",

        "module3": f"""Using ONLY the verified Module 3 (Solvency & Financial Distress) JSON below, write a **Comprehensive Solvency & Distress Interpretation Statement** (180-240 words) structured into:
- **Leverage & Debt-Servicing Capacity** (interpret D/E, Interest Coverage, DSCR Proxy)
- **Multi-Model Distress Triangulation** (reconcile Altman Z/Z'', Ohlson O default probability, Springate S, and Zmijewski X — highlight where models agree or diverge and why)
- **Credit Risk & Pricing Implication** (state impact on internal credit rating, collateral cover, or tenor limits)

VERIFIED MODULE 3 DATA:
{json.dumps({'company': payload['company'], 'module3': payload['module3_distress']}, indent=2)}""",

        "peer": f"""Using ONLY the verified Peer Benchmarking JSON below, write a **Comprehensive Peer Group Anomaly Interpretation** (160-220 words):
- Explain the **Peer Group Anomaly Index** and whether the target is an industry leader or a negative outlier.
- Pinpoint the 2-3 metrics with the largest divergence from sector peers (citing exact numbers).
- Conclude whether the divergence reflects healthy business differentiation or a credit red flag.

VERIFIED PEER DATA:
{json.dumps({'company': payload['company'], 'peer_benchmarking': payload.get('peer_benchmarking', {})}, indent=2)}""",
    }

    prompt = prompts[section]
    ai_text, err = _call_gemini(prompt, api_key=api_key, model_name=model_name)
    if ai_text:
        return {"text": ai_text, "used_ai": True, "prompt_used": prompt, "warning": None}
    return {
        "text": _deterministic_fallback(section, payload),
        "used_ai": False,
        "prompt_used": prompt,
        "warning": err,
    }


def ask_credit_copilot(
    question: str,
    payload: Dict,
    api_key: Optional[str],
    model_name: str = "gemini-2.5-flash",
) -> Dict:
    """Grounded interactive Q&A copilot for follow-up credit analyst queries."""
    prompt = f"""Answer the Credit Risk Analyst's question strictly using the verified financial & forensic JSON below.
Cite exact numbers and years from the JSON. If a requested detail is not in the JSON, explicitly state that it requires Annual Report footnote verification.

ANALYST QUESTION:
{question}

VERIFIED COMPANY & PEER JSON:
{json.dumps(payload, indent=2)}"""

    ai_text, err = _call_gemini(prompt, api_key=api_key, model_name=model_name)
    if ai_text:
        return {"text": ai_text, "used_ai": True, "prompt_used": prompt, "warning": None}
    return {
        "text": (
            f"**Offline Copilot Notice:** {err}\n\n"
            f"Enter a valid Gemini API key in the sidebar to ask free-form questions about "
            f"**{payload['company']['name']}** (CEWIS: {payload['cewis_summary']['cewis']}/100)."
        ),
        "used_ai": False,
        "prompt_used": prompt,
        "warning": err,
    }

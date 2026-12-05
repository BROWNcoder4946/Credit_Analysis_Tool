"""
app.py — CreditLens AI
AI-Powered Corporate Credit Risk, Financial Statement Analysis & Forensic Early-Warning System
Primary Stakeholder: Commercial Banking / Corporate Credit Risk Analyst
"""

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from data_ingestion import SECTOR_PRESETS, fetch_company_data
from financial_engine import compute_module1_liquidity
from forensic_engine import compute_module2_forensics, compute_module3_distress
from composite_score import compute_cewis, compute_peer_comparison
from ai_analyst import (
    build_verified_payload,
    generate_section_interpretation,
    ask_credit_copilot,
)
from export_audit_excel import build_verification_workbook

# --- Page Config & Styling ---
st.set_page_config(
    page_title="CreditLens AI | Corporate Credit & Forensic DSS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .verdict-banner {
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    .verdict-title { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.9; margin-bottom: 0.2rem; }
    .verdict-main { font-size: 1.35rem; font-weight: 700; margin: 0; }
    .verdict-sub { font-size: 0.92rem; opacity: 0.95; margin-top: 0.3rem; }
    .ai-box {
        background-color: #f8fafc;
        border-left: 4px solid #1b365d;
        padding: 1.1rem 1.3rem;
        border-radius: 0 8px 8px 0;
        margin-top: 0.6rem;
        margin-bottom: 1rem;
    }
    .flag-red { background: #fef2f2; border-left: 4px solid #dc2626; padding: 0.6rem 0.9rem; border-radius: 4px; margin-bottom: 0.45rem; color: #7f1d1d; font-size: 0.92rem; }
    .flag-green { background: #f0fdf4; border-left: 4px solid #16a34a; padding: 0.6rem 0.9rem; border-radius: 4px; margin-bottom: 0.45rem; color: #14532d; font-size: 0.92rem; }
</style>
""", unsafe_allow_html=True)


def run_company_pipeline(ticker: str, tacr_weights: dict, gnp_index: float, gov_inputs: dict = None, mfg_override=None):
    data = fetch_company_data(ticker)
    df = data["financials_cr"]
    mod1 = compute_module1_liquidity(df, tacr_weights=tacr_weights)
    mod2 = compute_module2_forensics(df, data["raw_statement_numbers"])
    mod3 = compute_module3_distress(df, data["meta"], gnp_index=gnp_index, is_manufacturing=mfg_override)
    cewis = compute_cewis(mod1, mod2, mod3, gov_inputs=gov_inputs)
    return {"data": data, "mod1": mod1, "mod2": mod2, "mod3": mod3, "cewis": cewis}


def _fmt(v, suffix="", dec=2):
    if v is None or pd.isna(v):
        return "N/A"
    return f"{v:,.{dec}f}{suffix}"


# --- Sidebar Controls ---
with st.sidebar:
    st.title("🛡️ CreditLens AI")
    st.caption("Commercial Banking Credit & Forensic DSS")
    st.divider()

    st.subheader("1. Target & NSE Sector Peers")
    preset_name = st.selectbox("Sector Preset / Demo Mode", list(SECTOR_PRESETS.keys()), index=0)
    preset = SECTOR_PRESETS[preset_name]

    target_ticker = st.text_input("Target NSE Ticker", value=preset["target"]).strip().upper()
    peers_raw = st.text_input("Sector Peers (comma-separated, 2-3)", value=", ".join(preset["peers"]))
    peer_tickers = [p.strip().upper() for p in peers_raw.split(",") if p.strip() and p.strip().upper() != target_ticker][:3]

    altman_mode = st.selectbox(
        "Altman Z-Score Variant",
        ["Auto (by Sector)", "Z (Public Manufacturing)", "Z'' (Non-Mfg / Emerging)"],
        index=0,
    )
    mfg_override = None if altman_mode.startswith("Auto") else (True if "Manufacturing" in altman_mode else False)

    st.divider()
    st.subheader("2. Gemini AI Engine")
    
    default_key = ""
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_key = os.environ.get("GEMINI_API_KEY", "")

    gemini_api_key = st.text_input(
    "Gemini API Key",
    value=default_key,
    type="password",
    help="Pre-loaded via Streamlit Secrets if deployed, or paste your own key here.",
    )
    
    gemini_model = st.selectbox("Gemini Model", ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-4-neon"], index=0)

    with st.expander("3. Forensic & Governance Disclosures (Optional)", expanded=False):
        audit_opinion = st.selectbox(
            "Statutory Audit Opinion",
            ["Unqualified (Clean)", "Qualified Opinion", "Adverse Opinion", "Disclaimer of Opinion"],
        )
        promoter_pledge = st.slider("Promoter Share Pledge (%)", 0.0, 100.0, 0.0, 1.0)
        rpt_advances_pct = st.slider("Related-Party Advances (% of Revenue)", 0.0, 60.0, 0.0, 1.0)
        gov_inputs = {
            "audit_opinion": audit_opinion,
            "promoter_pledge_pct": promoter_pledge,
            "rpt_advances_pct_rev": rpt_advances_pct,
        }

    with st.expander("4. Model Parameters (TACR & Ohlson)", expanded=False):
        w_rec = st.slider("TACR Receivable Haircut Weight", 0.50, 1.00, 0.80, 0.05)
        w_inv = st.slider("TACR Inventory Haircut Weight", 0.20, 0.80, 0.40, 0.05)
        gnp_index = st.number_input("Ohlson GNP Price Index", min_value=50.0, max_value=500.0, value=185.0, step=5.0)
        tacr_weights = {"cash": 1.00, "receivables": w_rec, "inventory": w_inv}

    run_btn = st.button("🚀 Run Credit & Forensic Analysis", type="primary", use_container_width=True)


# --- State & Execution ---
config_sig = (target_ticker, tuple(peer_tickers), mfg_override, tuple(gov_inputs.items()), tuple(tacr_weights.items()), gnp_index)
if "analysis_cache" not in st.session_state or run_btn or st.session_state.get("last_sig") != config_sig:
    with st.spinner(f"Fetching financials & running forensic models for {target_ticker} and {len(peer_tickers)} peers..."):
        try:
            target_bundle = run_company_pipeline(target_ticker, tacr_weights, gnp_index, gov_inputs, mfg_override)
            peer_bundles = []
            peer_errors = []
            for pt in peer_tickers:
                try:
                    peer_bundles.append(run_company_pipeline(pt, tacr_weights, gnp_index, None, mfg_override))
                except Exception as pe:
                    peer_errors.append(f"{pt}: {pe}")

            peer_result = compute_peer_comparison(target_bundle, peer_bundles)
            payload = build_verified_payload(target_bundle, peer_result)

            st.session_state["analysis_cache"] = {
                "target": target_bundle,
                "peers": peer_bundles,
                "peer_result": peer_result,
                "peer_errors": peer_errors,
                "payload": payload,
                "ai_cache": {},
                "chat_history": [],
            }
            st.session_state["last_sig"] = config_sig
        except Exception as e:
            st.error(f"Could not analyze `{target_ticker}`: {e}")
            st.info("Tip: Verify the NSE ticker ends with `.NS` (e.g., `TATASTEEL.NS`) or select **Demo Mode** in the sidebar.")
            st.stop()

state = st.session_state["analysis_cache"]
target = state["target"]
meta = target["data"]["meta"]
mod1 = target["mod1"]
mod2 = target["mod2"]
mod3 = target["mod3"]
cewis = target["cewis"]
peer_res = state["peer_result"]
payload = state["payload"]

if state["peer_errors"]:
    st.warning("Some peers could not be fetched: " + " | ".join(state["peer_errors"]))


def get_ai_section(section_key: str):
    cache_key = f"{section_key}_{bool(gemini_api_key)}_{gemini_model}"
    if cache_key not in state["ai_cache"]:
        with st.spinner(f"Generating Gemini AI interpretation for {section_key}..."):
            state["ai_cache"][cache_key] = generate_section_interpretation(
                section_key, payload, api_key=gemini_api_key, model_name=gemini_model
            )
    return state["ai_cache"][cache_key]


def render_ai_panel(section_key: str, title: str):
    res = get_ai_section(section_key)
    badge = "✨ Gemini AI Verified Synthesis" if res["used_ai"] else "⚙️ Deterministic Analyst Engine (Add Gemini API Key for LLM)"
    st.markdown(f"**{title}** &nbsp; `{badge}`")
    if res["warning"] and gemini_api_key:
        st.caption(f"⚠️ {res['warning']}")
    st.markdown(f"<div class='ai-box'>\n\n{res['text']}\n\n</div>", unsafe_allow_html=True)
    with st.expander("🔍 Inspect Exact Prompt & Verification Audit Trail", expanded=False):
        st.code(res["prompt_used"][:2500] + ("\n... [truncated for display]" if len(res["prompt_used"]) > 2500 else ""), language="markdown")


# --- Header ---
st.markdown(f"## 🛡️ CreditLens AI — {meta['name']} (`{meta['ticker']}`)")
st.caption(
    f"Sector: **{meta['sector']}** | Industry: **{meta['industry']}** | "
    f"Market Cap: **₹{_fmt(meta.get('market_cap_cr'), ' Cr', 0)}** | Source: **{meta['source']}**"
)

# --- Navigation Tabs ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Executive Credit View",
    "💧 Module 1: Cash & Liquidity",
    "🔬 Module 2: Earnings & Forensics",
    "⚖️ Module 3: Solvency & Distress",
    "📈 Peer Benchmarking",
    "🤖 AI Copilot & Excel Audit",
])

# ==============================================================================
# TAB 1: EXECUTIVE CREDIT LANDING PAGE (5-SECOND DECISION VIEW)
# ==============================================================================
with tab1:
    st.markdown(f"""
    <div class="verdict-banner" style="background: linear-gradient(135deg, {cewis['color']}, #1e293b);">
        <div class="verdict-title">Primary Credit Risk Decision — {meta['name']}</div>
        <div class="verdict-main">{cewis['verdict']}</div>
        <div class="verdict-sub">
            CEWIS Score: <strong>{cewis['cewis']}/100</strong> ({cewis['band']}) &nbsp;|&nbsp;
            Peer Anomaly Index: <strong>{peer_res['peer_anomaly_index']:+.2f} σ</strong> ({peer_res['anomaly_status']})
        </div>
    </div>
    """, unsafe_allow_html=True)

    c_gauge, c_pillars, c_flags = st.columns([1.15, 1.1, 1.45])

    with c_gauge:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=cewis["cewis"],
            title={"text": "CEWIS Score (0–100)", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": cewis["color"]},
                "steps": [
                    {"range": [0, 35], "color": "#fee2e2"},
                    {"range": [35, 55], "color": "#ffedd5"},
                    {"range": [55, 75], "color": "#fef3c7"},
                    {"range": [75, 100], "color": "#dcfce7"},
                ],
            },
        ))
        fig_gauge.update_layout(height=245, margin=dict(l=15, r=15, t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with c_pillars:
        st.markdown("**CEWIS Pillar Breakdown**")
        for pname, pval in cewis["pillars"].items():
            st.progress(int(pval), text=f"{pname}: **{pval}/100**")
        st.caption(
            f"Base Score: **{cewis['base_score']}** | "
            f"Contradiction Penalty: **-{cewis['contradiction_penalty']}** | "
            f"Governance Penalty: **-{cewis['governance_penalty']}**"
        )

    with c_flags:
        st.markdown("**Top Automated Red Flags & Green Lights**")
        if cewis["red_flags"]:
            for rf in cewis["red_flags"][:3]:
                st.markdown(f"<div class='flag-red'>🚩 {rf}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='flag-green'>✅ No critical automated red flags triggered.</div>", unsafe_allow_html=True)
        for gl in cewis["green_lights"][:2]:
            st.markdown(f"<div class='flag-green'>🟢 {gl}</div>", unsafe_allow_html=True)

    # Quick KPI strip
    m1_l = mod1["latest"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Current Ratio vs TACR", f"{_fmt(m1_l.get('Current_Ratio'), 'x')}", f"TACR: {_fmt(m1_l.get('TACR'), 'x')}")
    k2.metric("Cash Conv. (CCE)", _fmt(m1_l.get("CCE_Pct"), "%", 1), "Target > 70%")
    k3.metric("Beneish M-Score", _fmt(mod2["beneish"].get("m_score")), "Cutoff: -2.22")
    k4.metric("Ohlson Default Prob", _fmt(mod3["ohlson"].get("default_prob_pct"), "%", 1), mod3["ohlson"]["status"].split("(")[0])
    k5.metric("Altman Z-Score", _fmt(mod3["altman"].get("score")), mod3["altman"]["zone"])

    st.divider()
    render_ai_panel("executive", "Executive AI Credit Committee Memo")

    # Trend chart: Revenue vs EBITDA vs CFO
    df_m1 = mod1["table"].reset_index()
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Bar(x=df_m1["Year"], y=df_m1["Revenue_Cr"], name="Revenue (₹ Cr)", marker_color="#94a3b8"))
    fig_trend.add_trace(go.Bar(x=df_m1["Year"], y=df_m1["EBITDA_Cr"], name="EBITDA (₹ Cr)", marker_color="#2563eb"))
    fig_trend.add_trace(go.Scatter(x=df_m1["Year"], y=df_m1["CFO_Cr"], name="Operating Cash Flow (₹ Cr)", mode="lines+markers", line=dict(color="#16a34a", width=3)))
    fig_trend.update_layout(title="Earnings vs. Cash Reality (₹ Crores)", barmode="group", height=320, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_trend, use_container_width=True)


# ==============================================================================
# TAB 2: MODULE 1 — CASH FLOW & REAL LIQUIDITY
# ==============================================================================
with tab2:
    st.subheader("Module 1: Cash Flow & Real Liquidity Reality Check")
    l1, l2, l3, l4, l5 = st.columns(5)
    l1.metric("Current Ratio", _fmt(m1_l.get("Current_Ratio"), "x"))
    l2.metric("Time-Adj. Current (TACR)", _fmt(m1_l.get("TACR"), "x"))
    l3.metric("OCF Ratio (CFO/CL)", _fmt(m1_l.get("OCF_Ratio"), "x"))
    l4.metric("Working Capital Days", _fmt(m1_l.get("WC_Days"), " d", 1))
    l5.metric("Defensive Interval (DIR)", _fmt(m1_l.get("DIR_Days"), " d", 0))

    col_a, col_b = st.columns(2)
    with col_a:
        fig_liq = go.Figure()
        fig_liq.add_trace(go.Scatter(x=df_m1["Year"], y=df_m1["Current_Ratio"], name="Current Ratio", mode="lines+markers", line=dict(color="#3b82f6", width=2.5)))
        fig_liq.add_trace(go.Scatter(x=df_m1["Year"], y=df_m1["TACR"], name="TACR (Haircut)", mode="lines+markers", line=dict(color="#f59e0b", width=2.5)))
        fig_liq.add_trace(go.Scatter(x=df_m1["Year"], y=df_m1["OCF_Ratio"], name="OCF Ratio (CFO/CL)", mode="lines+markers", line=dict(color="#dc2626", width=2.5)))
        fig_liq.update_layout(title="Paper Liquidity vs. Cash Liquidity", height=320, margin=dict(l=15, r=15, t=45, b=15))
        st.plotly_chart(fig_liq, use_container_width=True)

    with col_b:
        fig_wc = go.Figure()
        fig_wc.add_trace(go.Bar(x=df_m1["Year"], y=df_m1["DSO_Days"], name="DSO (Receivable Days)", marker_color="#ef4444"))
        fig_wc.add_trace(go.Bar(x=df_m1["Year"], y=df_m1["DIO_Days"], name="DIO (Inventory Days)", marker_color="#f59e0b"))
        fig_wc.add_trace(go.Scatter(x=df_m1["Year"], y=df_m1["CCC_Days"], name="Cash Conversion Cycle (CCC)", mode="lines+markers", line=dict(color="#1b365d", width=3)))
        fig_wc.update_layout(title="Working Capital Blockage & CCC (Days)", barmode="group", height=320, margin=dict(l=15, r=15, t=45, b=15))
        st.plotly_chart(fig_wc, use_container_width=True)

    render_ai_panel("module1", "Module 1 Comprehensive AI Interpretation (Cash & Liquidity)")
    st.dataframe(mod1["table"].round(2), use_container_width=True)


# ==============================================================================
# TAB 3: MODULE 2 — EARNINGS QUALITY & FORENSIC ANALYTICS
# ==============================================================================
with tab3:
    st.subheader("Module 2: Earnings Quality & Forensic Analytics")
    acc = mod2["latest_accruals"]
    ben = mod2["beneish"]
    mon = mod2["montier"]
    bf = mod2["benford"]

    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("Sloan Ratio (TATA)", _fmt(acc.get("Sloan_Ratio_Pct"), "%", 1))
    f2.metric("BS Accrual Ratio", _fmt(acc.get("BS_Accrual_Ratio_Pct"), "%", 1))
    f3.metric("Beneish M-Score", _fmt(ben.get("m_score")), "Flag if > -2.22")
    f4.metric("Montier C-Score", f"{mon.get('c_score')}/6" if mon.get("c_score") is not None else "N/A")
    f5.metric("Benford KS Stat", _fmt(bf.get("ks_stat"), "", 4), f"Cutoff: {_fmt(bf.get('cutoff_5pct'), '', 4)}")

    c_left, c_right = st.columns(2)
    with c_left:
        if not bf["table"].empty:
            fig_bf = go.Figure()
            fig_bf.add_trace(go.Bar(x=bf["table"]["Digit"], y=bf["table"]["Actual_Pct"], name="Actual (%)", marker_color="#1b365d"))
            fig_bf.add_trace(go.Scatter(x=bf["table"]["Digit"], y=bf["table"]["Expected_Pct"], name="Benford Expected (%)", mode="lines+markers", line=dict(color="#dc2626", width=2.5)))
            fig_bf.update_layout(title=f"Benford's Law First-Digit Distribution (N={bf['n_observations']})", xaxis_title="Leading Digit", yaxis_title="Frequency (%)", height=330)
            st.plotly_chart(fig_bf, use_container_width=True)

    with c_right:
        if ben.get("components"):
            comp_df = pd.DataFrame(list(ben["components"].items()), columns=["Index", "Value"])
            fig_m = px.bar(comp_df, x="Index", y="Value", title="Beneish M-Score 8-Factor Components", color="Value", color_continuous_scale="RdYlGn_r")
            fig_m.add_hline(y=1.0, line_dash="dash", line_color="gray")
            fig_m.update_layout(height=330)
            st.plotly_chart(fig_m, use_container_width=True)

    render_ai_panel("module2", "Module 2 Comprehensive AI Interpretation (Earnings Quality & Forensics)")

    c_t1, c_t2 = st.columns(2)
    with c_t1:
        st.markdown("**Montier C-Score Checklist (Cooking-the-Books Signals)**")
        if mon.get("checks"):
            st.dataframe(pd.DataFrame(mon["checks"]), use_container_width=True, hide_index=True)
    with c_t2:
        st.markdown("**Multi-Year Accrual Ratios (%)**")
        st.dataframe(mod2["accrual_table"].round(2), use_container_width=True)

    if mod2["notes"]:
        st.caption("ℹ️ Forensic Data Notes: " + " | ".join(mod2["notes"]))


# ==============================================================================
# TAB 4: MODULE 3 — SOLVENCY & FINANCIAL DISTRESS
# ==============================================================================
with tab4:
    st.subheader("Module 3: Solvency & Multi-Model Financial Distress")
    s_l = mod3["latest_solvency"]
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Debt / Equity", _fmt(s_l.get("Debt_to_Equity"), "x"))
    d2.metric("Interest Coverage", _fmt(s_l.get("Interest_Coverage"), "x"))
    d3.metric(f"Altman {mod3['altman']['variant'].split()[0]}", _fmt(mod3["altman"].get("score")), mod3["altman"]["zone"])
    d4.metric("Ohlson Default Prob", _fmt(mod3["ohlson"].get("default_prob_pct"), "%", 1))
    d5.metric("Springate S-Score", _fmt(mod3["springate"].get("s_score")), "Cutoff: 0.862")

    dist_summary = pd.DataFrame([
        {"Model": f"Altman {mod3['altman']['variant']}", "Score": mod3["altman"].get("score"), "Benchmark / Cutoff": str(mod3["altman"].get("cutoffs")), "Assessment": mod3["altman"]["zone"]},
        {"Model": "Ohlson O-Score (Logit)", "Score": mod3["ohlson"].get("o_score"), "Benchmark / Cutoff": "Prob > 50% High Risk", "Assessment": f"P = {mod3['ohlson'].get('default_prob_pct')}% — {mod3['ohlson']['status']}"},
        {"Model": "Springate S-Score", "Score": mod3["springate"].get("s_score"), "Benchmark / Cutoff": ">= 0.862 Stable", "Assessment": mod3["springate"]["status"]},
        {"Model": "Zmijewski X-Score (Probit)", "Score": mod3["zmijewski"].get("x_score"), "Benchmark / Cutoff": "X > 0 High Distress", "Assessment": f"P = {mod3['zmijewski'].get('distress_prob_pct')}% — {mod3['zmijewski']['status']}"},
    ])
    st.dataframe(dist_summary, use_container_width=True, hide_index=True)

    solv_df = mod3["solvency_table"].reset_index()
    fig_solv = go.Figure()
    fig_solv.add_trace(go.Bar(x=solv_df["Year"], y=solv_df["Total_Debt_Cr"], name="Total Debt (₹ Cr)", marker_color="#dc2626"))
    fig_solv.add_trace(go.Bar(x=solv_df["Year"], y=solv_df["Total_Equity_Cr"], name="Total Equity (₹ Cr)", marker_color="#16a34a"))
    fig_solv.update_layout(title="Capital Structure Evolution: Debt vs. Equity (₹ Crores)", barmode="group", height=320)
    st.plotly_chart(fig_solv, use_container_width=True)

    render_ai_panel("module3", "Module 3 Comprehensive AI Interpretation (Solvency & Distress)")


# ==============================================================================
# TAB 5: PEER BENCHMARKING & ANOMALY INDEX
# ==============================================================================
with tab5:
    st.subheader("NSE Sector Peer Benchmarking & Peer Group Anomaly Index")
    st.metric(
        "Peer Group Anomaly Index (Positive σ = Riskier Outlier vs. Peers)",
        f"{peer_res['peer_anomaly_index']:+.2f} σ",
        peer_res["anomaly_status"],
    )

    p_df = peer_res["table"].reset_index()
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        fig_cewis_p = px.bar(
            p_df, x="Ticker", y="CEWIS (0-100)", color="CEWIS (0-100)",
            color_continuous_scale="RdYlGn", range_color=[0, 100],
            title="CEWIS Credit Integrity Score: Target vs. Sector Peers",
        )
        fig_cewis_p.update_layout(height=320)
        st.plotly_chart(fig_cewis_p, use_container_width=True)

    with col_p2:
        if peer_res["metric_z_scores"]:
            z_df = pd.DataFrame(list(peer_res["metric_z_scores"].items()), columns=["Metric", "Risk_Z_Score"])
            fig_z = px.bar(
                z_df, x="Metric", y="Risk_Z_Score", color="Risk_Z_Score",
                color_continuous_scale="RdYlGn_r",
                title="Target Risk Distance from Peer Mean (Z-Score σ)",
            )
            fig_z.add_hline(y=0, line_color="black")
            fig_z.update_layout(height=320)
            st.plotly_chart(fig_z, use_container_width=True)

    render_ai_panel("peer", "Comprehensive AI Peer Benchmarking & Anomaly Commentary")
    st.dataframe(peer_res["table"].round(2), use_container_width=True)


# ==============================================================================
# TAB 6: INTERACTIVE AI COPILOT & AUDIT EXCEL EXPORT
# ==============================================================================
with tab6:
    st.subheader("Interactive Credit Analyst Copilot & Verifiable Excel Export")

    col_exp, col_json = st.columns([1.2, 1])
    with col_exp:
        excel_bytes = build_verification_workbook(target, peer_res)
        st.download_button(
            label="📥 Download Full Audit & Verification Workbook (.xlsx)",
            data=excel_bytes,
            file_name=f"CreditLens_Audit_{meta['ticker'].replace('.', '_')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )
        st.caption("Includes 6 formatted tabs: Executive Summary, Raw Financials, Module 1 Liquidity, Module 2 Forensics + Benford Chart, Module 3 Distress, and Peer Comparison.")

    with col_json:
        st.download_button(
            label="📄 Download Verified JSON Payload (AI Grounding Data)",
            data=json.dumps(payload, indent=2),
            file_name=f"CreditLens_Payload_{meta['ticker'].replace('.', '_')}.json",
            mime="application/json",
            use_container_width=True,
        )
        st.caption("Exact deterministic JSON passed to Gemini API — zero hallucinated arithmetic.")

    st.divider()
    st.markdown("**Ask the CreditLens AI Copilot** *(strictly grounded in the computed metrics above)*")

    sample_qs = [
        "Should we approve a ₹200 Cr working-capital limit enhancement for this borrower? What covenants are mandatory?",
        "Why do the Altman Z-Score and Ohlson O-Score agree or disagree for this company?",
        "Which 2 line items should a forensic auditor inspect first based on Beneish M-Score and Benford's Law?",
    ]
    q_cols = st.columns(3)
    selected_q = None
    for idx, sq in enumerate(sample_qs):
        if q_cols[idx].button(sq, key=f"sq_{idx}", use_container_width=True):
            selected_q = sq

    user_q = st.chat_input("Ask a credit risk or forensic follow-up question...")
    active_q = selected_q or user_q

    if active_q:
        ans = ask_credit_copilot(active_q, payload, api_key=gemini_api_key, model_name=gemini_model)
        state["chat_history"].append({"q": active_q, "a": ans["text"]})

    for turn in reversed(state["chat_history"]):
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            st.markdown(turn["a"])

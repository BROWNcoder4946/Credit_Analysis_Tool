"""
export_audit_excel.py
Generates a polished, multi-sheet Audit & Verification Excel Workbook (.xlsx)
so every number, ratio, forensic score, Benford table, and CEWIS weight can be verified.
"""

import io
from typing import Dict, Optional
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference


NAVY_FILL = PatternFill("solid", fgColor="1B365D")
SLATE_FILL = PatternFill("solid", fgColor="334E68")
ZEBRA_FILL = PatternFill("solid", fgColor="F4F7FA")
ACCENT_FILL = PatternFill("solid", fgColor="E6F0FA")
WHITE_BOLD = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1B365D")
SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1B365D")
BODY_FONT = Font(name="Calibri", size=10, color="1F2933")
THIN_BORDER = Border(
    left=Side(style="thin", color="D9E2EC"),
    right=Side(style="thin", color="D9E2EC"),
    top=Side(style="thin", color="D9E2EC"),
    bottom=Side(style="thin", color="D9E2EC"),
)


def _style_table(ws, start_row: int, df: pd.DataFrame, index_name: str = "Metric"):
    df_reset = df.reset_index()
    if df_reset.columns[0] in ("index", ""):
        df_reset.rename(columns={df_reset.columns[0]: index_name}, inplace=True)

    # Header row
    for c_idx, col_name in enumerate(df_reset.columns, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=str(col_name))
        cell.font = WHITE_BOLD
        cell.fill = NAVY_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER

    # Data rows
    for r_offset, (_, row) in enumerate(df_reset.iterrows(), start=1):
        r_idx = start_row + r_offset
        for c_idx, val in enumerate(row.values, start=1):
            v = None if pd.isna(val) else (round(float(val), 4) if isinstance(val, (int, float)) else str(val))
            cell = ws.cell(row=r_idx, column=c_idx, value=v)
            cell.font = BODY_FONT
            if r_offset % 2 == 0:
                cell.fill = ZEBRA_FILL
            cell.border = THIN_BORDER
            if isinstance(v, (int, float)):
                cell.number_format = "#,##0.00"
                cell.alignment = Alignment(horizontal="right")
            else:
                cell.alignment = Alignment(horizontal="left")

    return start_row + len(df_reset) + 2


def _autofit(ws):
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val = str(cell.value or "")
            max_len = max(max_len, min(len(val), 42))
        ws.column_dimensions[col_letter].width = max(max_len + 4, 13)


def build_verification_workbook(target_bundle: Dict, peer_result: Optional[Dict] = None) -> bytes:
    """Builds and returns the complete verification .xlsx workbook as bytes."""
    wb = openpyxl.Workbook()
    meta = target_bundle["data"]["meta"]
    mod1 = target_bundle["mod1"]
    mod2 = target_bundle["mod2"]
    mod3 = target_bundle["mod3"]
    cewis = target_bundle["cewis"]

    # --- Sheet 1: Executive Summary & CEWIS ---
    ws1 = wb.active
    ws1.title = "Executive_Summary"
    ws1["A1"] = f"CreditLens AI — Audit & Verification Workbook: {meta['name']} ({meta['ticker']})"
    ws1["A1"].font = TITLE_FONT
    ws1["A2"] = f"Sector: {meta['sector']} | Industry: {meta['industry']} | Source: {meta['source']}"
    ws1["A2"].font = BODY_FONT

    summary_rows = [
        ("Credit Verdict", cewis["verdict"]),
        ("CEWIS Composite Score (0-100)", cewis["cewis"]),
        ("Risk Band", cewis["band"]),
        ("Base Pillar Weighted Score", cewis["base_score"]),
        ("Solvency & Distress Pillar (40%)", cewis["pillars"]["Solvency & Distress (40%)"]),
        ("Cash & Real Liquidity Pillar (35%)", cewis["pillars"]["Cash & Real Liquidity (35%)"]),
        ("Forensic & Earnings Quality Pillar (25%)", cewis["pillars"]["Forensic & Earnings Quality (25%)"]),
        ("Cross-Signal Contradiction Penalty", -cewis["contradiction_penalty"]),
        ("Governance / Disclosure Penalty", -cewis["governance_penalty"]),
    ]
    ws1["A4"] = "CEWIS Score Decomposition"
    ws1["A4"].font = SECTION_FONT
    df_sum = pd.DataFrame(summary_rows, columns=["Parameter", "Value"]).set_index("Parameter")
    next_r = _style_table(ws1, 5, df_sum, index_name="Parameter")

    ws1.cell(row=next_r, column=1, value="Automated Red Flags").font = SECTION_FONT
    for i, rf in enumerate(cewis["red_flags"] or ["None"], start=1):
        ws1.cell(row=next_r + i, column=1, value=f"• {rf}").font = BODY_FONT
    ws1.freeze_panes = "A5"
    _autofit(ws1)

    # --- Sheet 2: Raw Standardized Financials (INR Cr) ---
    ws2 = wb.create_sheet("Raw_Financials_Cr")
    ws2["A1"] = "Standardized Annual Financial Statements (INR Crores)"
    ws2["A1"].font = TITLE_FONT
    _style_table(ws2, 3, target_bundle["data"]["financials_cr"], index_name="Line Item (₹ Cr)")
    ws2.freeze_panes = "B4"
    _autofit(ws2)

    # --- Sheet 3: Module 1 (Liquidity & Cash Quality) ---
    ws3 = wb.create_sheet("Module1_Liquidity")
    ws3["A1"] = "Module 1: Cash Flow & Real Liquidity Analysis"
    ws3["A1"].font = TITLE_FONT
    _style_table(ws3, 3, mod1["table"], index_name="Fiscal Year")
    ws3.freeze_panes = "B4"
    _autofit(ws3)

    # --- Sheet 4: Module 2 (Forensics & Benford) ---
    ws4 = wb.create_sheet("Module2_Forensics")
    ws4["A1"] = "Module 2: Earnings Quality, Beneish M-Score, Montier C-Score & Benford's Law"
    ws4["A1"].font = TITLE_FONT
    ws4["A3"] = "1. Multi-Year Accrual Ratios"
    ws4["A3"].font = SECTION_FONT
    r = _style_table(ws4, 4, mod2["accrual_table"], index_name="Fiscal Year")

    ws4.cell(row=r, column=1, value=f"2. Beneish M-Score = {mod2['beneish'].get('m_score')} ({mod2['beneish'].get('status')})").font = SECTION_FONT
    if mod2["beneish"].get("components"):
        df_ben = pd.DataFrame(
            list(mod2["beneish"]["components"].items()), columns=["Component", "Value"]
        ).set_index("Component")
        r = _style_table(ws4, r + 1, df_ben, index_name="Component")

    ws4.cell(row=r, column=1, value=f"3. Montier C-Score = {mod2['montier'].get('c_score')}/6").font = SECTION_FONT
    if mod2["montier"].get("checks"):
        df_mon = pd.DataFrame(mod2["montier"]["checks"]).set_index("Criterion")
        r = _style_table(ws4, r + 1, df_mon, index_name="Criterion")

    bf = mod2["benford"]
    ws4.cell(row=r, column=1, value=f"4. Benford's Law (N={bf.get('n_observations')}, KS={bf.get('ks_stat')}, 5% Cutoff={bf.get('cutoff_5pct')})").font = SECTION_FONT
    if not bf["table"].empty:
        bf_start = r + 1
        _style_table(ws4, bf_start, bf["table"].set_index("Digit"), index_name="Digit")
        # Add Benford Bar Chart
        chart = BarChart()
        chart.title = "Benford's Law: Actual vs Expected (%)"
        chart.y_axis.title = "Percentage (%)"
        chart.x_axis.title = "Leading Digit"
        data_ref = Reference(ws4, min_col=3, max_col=4, min_row=bf_start, max_row=bf_start + 9)
        cats_ref = Reference(ws4, min_col=1, min_row=bf_start + 1, max_row=bf_start + 9)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.height = 10
        chart.width = 16
        ws4.add_chart(chart, f"H{bf_start}")
    _autofit(ws4)

    # --- Sheet 5: Module 3 (Solvency & Distress) ---
    ws5 = wb.create_sheet("Module3_Distress")
    ws5["A1"] = "Module 3: Solvency & Multi-Model Financial Distress"
    ws5["A1"].font = TITLE_FONT
    r = _style_table(ws5, 3, mod3["solvency_table"], index_name="Fiscal Year")

    distress_rows = [
        ("Altman Model", mod3["altman"]["variant"], mod3["altman"].get("score"), mod3["altman"]["zone"]),
        ("Ohlson O-Score", "9-Factor Logit", mod3["ohlson"].get("o_score"), f"Prob = {mod3['ohlson'].get('default_prob_pct')}% ({mod3['ohlson']['status']})"),
        ("Springate S-Score", "Cutoff 0.862", mod3["springate"].get("s_score"), mod3["springate"]["status"]),
        ("Zmijewski X-Score", "Probit Model", mod3["zmijewski"].get("x_score"), f"Prob = {mod3['zmijewski'].get('distress_prob_pct')}% ({mod3['zmijewski']['status']})"),
    ]
    df_dist = pd.DataFrame(distress_rows, columns=["Model", "Specification", "Score", "Signal"]).set_index("Model")
    _style_table(ws5, r, df_dist, index_name="Model")
    _autofit(ws5)

    # --- Sheet 6: Peer Comparison ---
    if peer_result is not None and not peer_result["table"].empty:
        ws6 = wb.create_sheet("Peer_Comparison")
        ws6["A1"] = f"NSE Sector Peer Comparison | Peer Anomaly Index: {peer_result['peer_anomaly_index']} σ ({peer_result['anomaly_status']})"
        ws6["A1"].font = TITLE_FONT
        _style_table(ws6, 3, peer_result["table"], index_name="Ticker")
        ws6.freeze_panes = "C4"
        _autofit(ws6)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()

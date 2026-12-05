# CreditLens AI — Corporate Credit Risk & Forensic Early-Warning System

An AI-powered Financial Statement Analysis, Forensic Auditing, and Credit Decision-Support System built for **Commercial Banking / Corporate Credit Risk Analysts**.

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Set your Gemini API key as an environment variable, or enter it directly in the sidebar:
   ```bash
   export GEMINI_API_KEY="your_api_key_here"
   ```
3. Launch the dashboard:
   ```bash
   streamlit run app.py
   ```

## Architecture
- `data_ingestion.py` — 3-Layer Hybrid Pipeline (`yfinance` live NSE fetcher + local cache + smart missing-data guard + offline Demo Mode).
- `financial_engine.py` — Module 1: Current Ratio, TACR, OCF Ratio, CCE, WC Days, CCC (DSO/DIO/DPO), DIR.
- `forensic_engine.py` — Module 2 (Sloan/BS/CF Accruals, Beneish M-Score, Montier C-Score, Benford's Law KS) & Module 3 (Altman Z/Z'', Ohlson O-Score, Springate S, Zmijewski X).
- `composite_score.py` — Proprietary **Credit Early-Warning & Integrity Score (CEWIS, 0–100)**, Cross-Signal Contradiction Engine, and Peer Group Anomaly Index.
- `ai_analyst.py` — Official `google-genai` Gemini API integration generating comprehensive module interpretations + Interactive Copilot + Prompt Audit Trail.
- `export_audit_excel.py` — 1-click multi-sheet `openpyxl` Verification Workbook (`.xlsx`) with charts and styling.
- `app.py` — 6-tab Executive Streamlit Dashboard passing the 5-second decision test.

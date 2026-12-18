# Smart Data Auditor Pro

A single project containing **both**:

- `Smart_Data_Auditor_Pro.ipynb` — Jupyter Notebook version for learning, experiments, and step-by-step execution.
- `app.py` — Streamlit web app with the same workflow presented as a dashboard with a sidebar and four tabs.

## Streamlit UI features

1. Upload a CSV or load the included sample customer-churn dataset.
2. **Data audit & EDA:** preview, data-quality profile, numeric summary, distribution chart.
3. **Data cleaning:** choose numeric and categorical missing-value strategies, remove duplicates, inspect the cleaning report, download cleaned CSV.
4. **Anomaly detection:** Isolation Forest or Local Outlier Factor, choose numeric features and contamination, download the report.
5. **ML model:** choose a target, classification/regression/auto-detect, train baseline models, compare metrics and inspect the confusion matrix when applicable.

## Run locally

Use Python 3.10 or newer.

```bash
# 1. Extract this ZIP and open a terminal in the project folder
python -m venv .venv

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`).

## Deploy publicly with Streamlit Community Cloud

1. Create a GitHub repository and upload **all files and folders** from this project.
2. Open https://share.streamlihttpst.io/ and sign in with GitHub.
3. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
4. Deploy. Community Cloud installs dependencies from `requirements.txt`.

Keep `app.py`, `auditor.py`, `requirements.txt`, `.streamlit/config.toml`, and `data/sample_customer_churn.csv` in the repository. Do not upload private or sensitive datasets to a public GitHub repository. For a different public server (VPS/cloud VM), install the requirements and run `streamlit run app.py --server.address 0.0.0.0 --server.port 8501`; configure firewall/reverse proxy and HTTPS on that server.

## Run the notebook

Open `Smart_Data_Auditor_Pro.ipynb` in Jupyter Notebook, JupyterLab, or VS Code after installing the requirements. The notebook and Streamlit app share the same project purpose and core algorithms, but the notebook is cell-based while the Streamlit app provides the interactive web UI.

## Project structure

```text
Smart_Data_Auditor_Pro/
├── app.py
├── auditor.py
├── Smart_Data_Auditor_Pro.ipynb
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
└── data/
    └── sample_customer_churn.csv
```

**Note:** This is an educational/baseline data-auditing and ML project. Review data quality, leakage, model assumptions, and privacy before using it with real production data.

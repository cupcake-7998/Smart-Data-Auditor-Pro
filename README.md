# Smart Data Auditor Pro

Smart Data Auditor Pro is a small data-science project for checking a CSV, trying common cleaning steps, and exploring a few machine-learning methods. It comes in two forms: a Streamlit dashboard for an interactive walkthrough and a Jupyter notebook for working through the analysis cell by cell.

## Try the app

The app is available at [Smart Data Auditor Pro on Streamlit](https://smart-data-auditor-pro-ukyzwgziq38x9aosdqs4ro.streamlit.app/). You can upload your own CSV or start with the included customer-churn sample.

## What it can do

- Show a data-quality profile, preview, numeric summary, and distribution chart.
- Fill missing numeric and categorical values using the available strategies, and optionally remove duplicate rows.
- Flag potential anomalies with Isolation Forest or Local Outlier Factor.
- Train and compare Random Forest and Extra Trees baselines for classification or regression.
- Download the cleaned data and anomaly report as CSV files.

## Workflow

The audit, cleaning, anomaly detection, and modeling steps work from the same loaded dataset. Cleaning, anomaly detection, and model training are optional; use whichever parts fit your analysis.

```mermaid
flowchart TD
    A["Upload a CSV or load the sample"] --> B["Audit and explore"]
    A --> C["Clean missing values and duplicates"]
    A --> D["Detect potential anomalies"]
    A --> E["Optionally train baseline models"]
    B --> F["Review data types, missing values, duplicates, and summaries"]
    C --> G["Download cleaned CSV"]
    D --> H["Review and download anomaly report"]
    E --> I["Compare metrics and review the confusion matrix"]
```

## Run it locally

Use Python 3.10 or newer. From the project folder, run these commands in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Then open the local address printed in the terminal, usually `http://localhost:8501`.

To use the notebook instead, install the same requirements and open `Smart_Data_Auditor_Pro.ipynb` in JupyterLab, Jupyter Notebook, or VS Code.

## Deploy your own copy

The live app above is deployed from this GitHub repository using Streamlit Community Cloud. To deploy your own copy, create a Streamlit Community Cloud app from your GitHub repository, select the `main` branch, and set the main file to `app.py`. Streamlit installs the packages listed in `requirements.txt`.

## Project files

```text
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

## A note on using real data

This is an educational project, not a production auditing or prediction system. The anomaly flags are model estimates, and the baseline scores are not a guarantee of performance on new data. The hosted app is public, so do not upload private, confidential, or personally identifiable data.

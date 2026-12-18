# Dataset Benchmark Evaluation Dashboard & FAIRFLAG (HackNorth — Problem 1.4)

This folder contains:
1. **Benchmark Evaluation Web App (`benchmark_app.py` + `benchmark_engine.py`)** — A local Streamlit + Plotly dashboard for running on-demand performance and fairness evaluations on CSV datasets stored in `datasets_reference/` (`adult.csv` and PaySim `.csv`).
2. **The Naughty-or-Nice Radar / FAIRFLAG (`app.py`)** — Cost-aware, fair, and explainable order-and-returns fraud detection console for HackNorth Problem 1.4.

---

## Benchmark Evaluation Web App — Local Setup & Launch

### 1. Place Datasets in `datasets_reference/`
Create or populate the `datasets_reference/` folder inside this directory with your CSV files:
- `datasets_reference/adult.csv` — UCI Adult dataset (supports both headered CSVs and headerless 15-column UCI `adult.data` format; `?` and whitespace are cleaned automatically).
- `datasets_reference/<paysim_file>.csv` — PaySim mobile money fraud dataset (auto-detected by filename or `type` + `isFraud` columns).

### 2. Install Dependencies

Create and activate a virtual environment (optional, recommended):

```powershell
# Windows PowerShell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

*(If running on Windows without `pip` directly on PATH, use `py -m pip install -r requirements.txt`.)*

### 3. Start the Benchmark Website Locally

```bash
streamlit run benchmark_app.py
```

*(On Windows if `streamlit` is not directly on PATH, run `py -m streamlit run benchmark_app.py`.)*

Once started, open the local URL printed in the terminal (typically `http://localhost:8501`).

### What the Dashboard Evaluates
- **Dataset Status Indicator:** Scans `datasets_reference/` and shows all discovered `.csv` files along with auto-detected UCI Adult and PaySim targets. Click **Run / Refresh Benchmark Evaluation** (or **Rescan Folder**) on demand.
- **UCI Adult Evaluation:** Cleans whitespace and `?` missing values, splits train/test, fits a `RandomForestClassifier` preprocessing pipeline (`ColumnTransformer` + `SimpleImputer` + `OneHotEncoder`), and reports overall **Accuracy, Precision, Recall, F1, and False-Positive Rate** alongside a `fairlearn.metrics.MetricFrame` breakdown by `sex` (**False-Positive Rate, Selection Rate, Precision, Recall, and FPR Gap**) in both a table and interactive charts.
- **PaySim Evaluation:** Reads up to `nrows=50000` by default (configurable in the sidebar for fast browser runs or full-file loading), filters to `TRANSFER` and `CASH_OUT`, explicitly drops `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest` (plus high-cardinality ID/flag columns), trains a balanced `RandomForestClassifier` on `isFraud`, and displays **Precision, Recall, and False-Positive Rate** with safe handling for small/zero fraud counts in a sample.

---

## The Naughty-or-Nice Radar / FAIRFLAG (HackNorth — Problem 1.4)

Cost-aware, fair, and explainable order-and-returns fraud detection built for high-volume e-commerce spikes.

## Problem & Solution
During holiday order spikes, traditional fraud filters rely on rigid accuracy-first cutoffs that either miss costly fraud or unfairly over-flag honest shoppers—especially newer accounts—without clear explanations.

**The Naughty-or-Nice Radar** trains a `RandomForestClassifier` on seeded synthetic order-and-return data, tunes decision thresholds around real financial cost (missed fraud = `order_value`, false alarm = `$15.00` review fee), calibrates group-level thresholds with `fairlearn` to curb unfair false flags, generates plain-English `SHAP` (`TreeExplainer`) agent reasons, and provides a `Streamlit` console with a persisted human review and customer appeal workflow.

## Tech Stack & Components Used
- **Language & Data:** Python, NumPy, Pandas (seeded synthetic dataset of 4,000 orders and returns, zero real PII)
- **Machine Learning & Thresholding:** Scikit-learn (`RandomForestClassifier`, `ColumnTransformer`, `Pipeline`), Joblib, custom cost-based threshold optimizer
- **Explainability & Fairness:** SHAP (`TreeExplainer` for plain-English read-aloud agent explanations), Fairlearn (`MetricFrame` for group false-positive auditing and threshold calibration)
- **Interactive UI:** Streamlit (agent order console, persisted review/appeal audit log, Before vs. After fairness and cost charts, compliance tab)
- **Version Control & AI Tooling:** Git & GitHub, Antigravity (AI-assisted scaffolding, debugging, and documentation)

## Results (800 Held-Out Test Orders)

### Cost Threshold Optimization (Default `0.50` vs. Cost-Optimized `0.05`)
- **Single-Order Scoring Latency:** `7.32 ms` (`7.315 ms`)
- **Default Threshold (`0.50`):** Precision `40.0%` (`0.40`), Recall `3.28%` (`0.0328`), Total Cost `$18,633.31`
- **Cost-Optimized Threshold (`0.05`):** Precision `11.96%` (`0.1196`), Recall `59.02%` (`0.5902`), Total Cost `$10,107.72` (**`$8,525.59` / `45.8%` savings** vs. default)

### Group Fairness Calibration (Before vs. After)
`customer_group` is excluded from model training and inference features and used strictly for fairness auditing and post-hoc threshold calibration.

| Customer Group | Orders | Threshold (Before → After) | False-Positive Rate (Before → After) | Recall (Before → After) | Flagged Orders (Before → After) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `High_Return_Segment` | 104 | `0.05` → `0.055` | `74.12%` → `70.59%` | `73.68%` → `73.68%` | `77` → `74` |
| `New_Shopper` | 199 | `0.05` → `0.09` | `50.27%` → `31.89%` | `50.00%` → `35.71%` | `100` → `64` |
| `Regular_Member` | 384 | `0.05` → `0.05` | `23.37%` → `23.37%` | `56.25%` → `56.25%` | `95` → `95` |
| `VIP_Member` | 113 | `0.05` → `0.05` | `22.77%` → `22.77%` | `50.00%` → `50.00%` | `29` → `29` |

- **Overall (After Fairness Calibration):** Precision `12.98%`, Recall `55.74%`, Overall FPR `30.85%` (down from `35.86%`), Total Cost **`$9,858.36`** (**`47.1%` / `$8,774.95` total reduction** vs. `$18,633.31` default)
- **Max False-Positive Gap (`Highest - Lowest`):** Narrowed from **`51.35%` (`0.5135`) → `47.82%` (`0.4782`)** (`-3.53` percentage points)

### Trade-Offs & Limitations
- Raising the threshold for `New_Shopper` cut wrongful false flags by `18.38` percentage points (`50.27%` → `31.89%`), while lowering `New_Shopper` recall from `50.00%` to `35.71%`.
- `High_Return_Segment` still shows a `70.59%` false-positive rate under the current four-feature set (`order_value`, `account_age_days`, `return_rate`, `payment_type`), motivating richer behavioral signals in future iterations.

## How to Run Locally

```bash
python -m venv venv
# Activate your virtual environment (Windows PowerShell):
.\venv\Scripts\Activate.ps1
# Or on macOS/Linux:
# source venv/bin/activate

pip install numpy pandas scikit-learn joblib fairlearn shap streamlit

python generate_data.py
python train_and_threshold.py
python fairness_and_explanations.py
streamlit run app.py
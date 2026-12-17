# Customer Segmentation Analytics

A Streamlit dashboard for exploring prepared customer segments and estimating
the segment of a new customer. The app uses a saved preprocessing/model bundle
with scaling, PCA, and K-Means; it does not train the model.

## Dashboard features

- **Overview:** customer and segment counts, average spend/income, and
  segment-level charts and summaries.
- **Segment Analysis:** compare spending and purchase-channel patterns, inspect
  a sample of customer rows, and download the selected segment as CSV.
- **Predict Customer:** enter customer attributes, predict a segment, and view
  a suggested marketing action. Prediction history is kept in Streamlit session
  state and can be downloaded from the active session.

The suggested actions are generic examples, not business recommendations
validated by an experiment.

## Requirements and setup

Python 3.9+ is recommended. From the repository directory:

```bash
python -m venv .venv
```

Activate the virtual environment, then install the dependencies:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The app expects these files next to `app.py`:

- `segmentation_model.pkl` — a trusted model bundle with `scaler`, `pca`,
  `kmeans`, `features`, and `names` entries.
- `customers_with_segments.csv` — the prepared customer table, including
  `Segment`, `Total_Spent`, `Income`, and `Total_Purchases` columns.

Start the dashboard:

```bash
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`) to open in a
browser.

## Technology

Python, Streamlit, pandas, Plotly, scikit-learn, and joblib. Dependencies are
listed in `requirements.txt`.

## Data and model notes

The dashboard relies on the prepared CSV and serialized model already present
in this repository; no training script is included here. Use only data you are
authorized to process. Serialized joblib/pickle artifacts can execute code
when loaded, so only use model files from trusted sources. Predictions and
suggested actions are exploratory and should not be treated as guarantees.

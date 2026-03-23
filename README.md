# Aviation Delay Prediction — Business Intelligence Solution

A master's course project for **Strategic Information System Development**.

This system uses historical airport and flight data to predict flight delays
through time-series analysis and machine learning, presented via an interactive
business intelligence dashboard.

## Project Structure

```
aviation-predict/
├── data/               # Raw and processed datasets
├── notebooks/          # Jupyter notebooks for exploration
├── src/
│   ├── data_loader.py  # Load raw flight data
│   ├── preprocess.py   # Clean and prepare data
│   ├── features.py     # Feature engineering (incl. time series)
│   ├── train.py        # Train ML models
│   ├── evaluate.py     # Evaluate model performance
│   └── visualize.py    # BI-style charts and plots
├── app/
│   └── streamlit_app.py  # Interactive Streamlit dashboard
├── models/             # Saved trained models
├── outputs/            # Charts, reports, evaluation results
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place your dataset in data/ (see Data section below)

# 4. Run the full pipeline
python -m src.train

# 5. Launch the dashboard
streamlit run app/streamlit_app.py
```

## Data

This project expects a CSV file at `data/flights.csv` with columns such as:

| Column | Description |
|---|---|
| `FL_DATE` | Flight date (YYYY-MM-DD) |
| `OP_CARRIER` | Airline code |
| `ORIGIN` | Departure airport |
| `DEST` | Arrival airport |
| `CRS_DEP_TIME` | Scheduled departure time (HHMM) |
| `DEP_DELAY` | Departure delay in minutes (target) |
| `ARR_DELAY` | Arrival delay in minutes |
| `DISTANCE` | Flight distance in miles |
| `DAY_OF_WEEK` | Day of week (1=Monday … 7=Sunday) |

A good source is the [U.S. Bureau of Transportation Statistics](https://www.transtats.bts.gov/).

## Pipeline Overview

1. **Data Loading** — read raw CSV into a DataFrame
2. **Preprocessing** — handle missing values, parse dates, filter outliers
3. **Feature Engineering** — create time-series lag features, rolling averages,
   cyclical time encodings, and categorical encodings
4. **Model Training** — train XGBoost with time-aware train/test split
5. **Evaluation** — compute MAE, RMSE, R² and generate reports
6. **Visualization** — produce BI-style delay trend charts and dashboards
7. **Streamlit App** — interactive demo combining all of the above

## License

Academic use only — course project.

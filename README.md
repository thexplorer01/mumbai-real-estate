# Mumbai real estate trends

Explore 1,500 **synthetic** property listings across 20 localities in Streamlit. Use the filters to compare prices, inspect the map and export the rows behind a chart. A separate random forest estimates prices within this simulated dataset.

## A result you can check

Filter to **Bandra West**, **2 BHK** and **2023–2025**. The [included CSV](data/mumbai_real_estate.csv) has **19 matching rows** with a median of **₹31,902/sq ft** in `price_per_sqft`. Try removing the BHK filter and compare the sample sizes before interpreting the difference.

The predictor trains on the full dataset, even when the charts show a smaller selection. Its test scores measure how well the model fits the generator's assumptions. They cannot establish accuracy for real transactions.

## What it does

| Tab | What you get |
| --- | --- |
| **📊 Overview** | KPIs (median price, ₹/sqft, listings), price trend 2019–2025, ₹/sqft by locality, price-vs-area scatter, price distribution |
| **📍 Trends & Map** | ₹/sqft by zone over time, median price by BHK, interactive map of listings, cheapest vs priciest localities |
| **🤖 Price Predictor** | Random Forest model — pick locality, BHK, area, age, floor, type & furnishing and get an estimated price + typical range. Shows R², MAE and feature importance |
| **📋 Data** | Filtered listings table + **Download filtered CSV** button |

**Filters (sidebar, apply everywhere):** zone, locality, BHK, property type,
year, price (₹ Cr).

---

## Dataset and assumptions

The [generator](generate_data.py) uses locality-specific prices, property attributes and year effects to create listings for 2019–2025. These assumptions are part of the exercise. The repository contains no independent transaction data to validate them.

### Regenerate the data

Run this only in a disposable working copy. It writes to the same path as the sample CSV.


```bash
python generate_data.py
# -> data/mumbai_real_estate.csv
```

### Adapting another dataset

Work in a separate copy. Match all 16 columns in the CSV header, including a unique `listing_id` for the grouped counts. Check units, numeric types, missing coordinates and categories before running. The sidebar price slider spans ₹0.2–12 crore, so values outside that range will be excluded from charts.

## Project structure

```
mumbai-real-estate/
├── app.py                  # The whole Streamlit app (load → filter → chart → predict)
├── generate_data.py        # Builds data/mumbai_real_estate.csv (seeded, reproducible)
├── data/
│   └── mumbai_real_estate.csv
├── requirements.txt
├── .streamlit/config.toml  # Theme
└── README.md
```

### How the code works (step by step)

1. **`load_data()`** — `@st.cache_data` reads the CSV once; adds `price_cr`.
2. **Sidebar filters** — multiselects / sliders build one boolean mask;
   `filtered` is the dataframe every chart uses.
3. **KPIs + charts** — Plotly Express: line (trend), bar (locality / BHK),
   scatter (price vs area), histogram (distribution), `st.map` (locations).
4. **`train_model()`** — `@st.cache_resource` trains a
   `RandomForestRegressor(n_estimators=200)` on area, BHK, bathrooms, age,
   floor, year + one-hot locality / type / furnishing. 80/20 split,
   reports **R²** and **MAE**.
5. **`predict_price()`** — one-hot-encodes the form inputs, reindexes them
   to the training columns, and calls `model.predict()`.

---

## Run locally

```bash
# 1. Python 3.10+ required
python --version

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
streamlit run app.py
# -> open http://localhost:8501 in your browser
```

## Optional deployment

For Streamlit Community Cloud, select `thexplorer01/mumbai-real-estate`, branch `main` and entry point `app.py` after review. Keep the CSV and requirements file in their existing locations.

## Try these first

1. Filter to **Bandra West, 2 BHK, 2023–2025** — what is the median ₹/sqft?
2. Compare **South Mumbai vs Western Suburbs** on the Trends tab.
3. In the Predictor, keep everything fixed and change only the **locality**
   from Thane West → Malabar Hill — how much does the estimate jump?
4. Download the filtered CSV and open it in Excel / Google Sheets.

## Next ideas

- Add a real Kaggle dataset (see “Swap in real data” above)
- Add a train/delay version: same app shape, Mumbai suburban trains
  (Central / Western / Harbour lines, station, delay minutes)
- Add login / saved predictions, or a monthly price-index page

## Licence

This project is marked MIT in the original README. A standalone license file is still missing.

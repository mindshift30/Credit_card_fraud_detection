# Transaction Risk Desk

A synthetic-data fraud scoring demo. The web interface is a static site hosted on Vercel; a separate FastAPI service loads the trained scikit-learn model and handles predictions. The large source datasets are not included.

## Deploy

1. Push this repository to GitHub. `fraudTrain.csv`, `fraudTest.csv`, and `archive.zip` are excluded; the trained `fraud_pipeline.pkl` is included for the scoring API.
2. In Render, create a Blueprint from this repository and deploy `render.yaml`. Wait for the API service to become healthy and copy its public URL.
3. In Vercel, import the same repository as a project. Set the environment variable `API_BASE_URL` to the Render API URL (for example, `https://credit-card-fraud-api.onrender.com`) and deploy. The frontend build writes this URL into its generated config.
4. The Vercel site can score individual transactions and CSV uploads, keep review decisions in the browser session, and render the dashboard. The API accepts CSV files up to 10 MB and 10,000 rows.

The included Render blueprint allows cross-origin requests so the Vercel site can call the public demo API. For a private deployment, set `ALLOWED_ORIGINS` to the exact Vercel origin(s) instead of `*`.

## Run locally

Install frontend and API requirements:

```powershell
python -m pip install -r api/requirements.txt
```

Start the scoring API:

```powershell
uvicorn api.main:app --reload
```

In another terminal, build the static frontend with the local API URL:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
npm run build
python -m http.server 3000 --directory dist
```

Open `http://localhost:3000`. The older Streamlit interface is still available locally with `streamlit run app.py`; it also uses `fraud_pipeline.pkl`.

## Model and data

The API requires `fraud_pipeline.pkl`, included in this repository. It was trained from synthetic data using scikit-learn 1.9.1. The original training and test CSVs are intentionally excluded because of their size. To retrain, place `fraudTrain.csv` and `fraudTest.csv` beside `train.py`, install `requirements.txt`, and run `python train.py`. After retraining, verify the model and update the API's scikit-learn pin in `api/requirements.txt` to match the version used.

The scoring API reads only the approved transaction feature columns from uploaded CSVs. It does not use or retain card numbers, names, transaction IDs, or other identifier columns.

## Safety and limitations

This is a learning demo, not a production banking or real-card system. The data is synthetic; risk scores are estimates, not proof of fraud. Do not use the app to approve or reject real payments, and do not upload real customer or payment information. Review decisions are held only in the browser session until downloaded; there is no account system or persistent review database.

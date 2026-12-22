# Synthetic Transaction Fraud Demo

This demo trains a fraud-risk model using only the supplied synthetic Kaggle CSVs. It uses amount, category, transaction hour and weekday, customer age, city population, and customer-to-merchant distance. Names, card numbers, transaction IDs, and other identifiers are not used as features.

The large training and test CSVs, archive, and generated model are not stored in this repository. To train the model, place `fraudTrain.csv` and `fraudTest.csv` beside `train.py`; the model is generated locally by the training command below.

Install the requirements, then run:

```powershell
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

Training keeps every fraud row and samples up to 300,000 rows for practical run time. The script evaluates against `fraudTest.csv` without a random split and saves `fraud_pipeline.pkl`. Use `sample_queue.csv` in the Review queue tab to try analyst decisions. This is a demo for synthetic data, not a production banking or real-card system.
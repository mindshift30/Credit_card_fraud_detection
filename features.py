"""Feature preparation shared by model training and the Streamlit app."""

from __future__ import annotations

import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
    "amt",
    "hour",
    "day_of_week",
    "customer_age",
    "city_pop",
    "distance_km",
]
CATEGORICAL_FEATURES = ["category"]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
RAW_COLUMNS = [
    "trans_date_trans_time",
    "category",
    "amt",
    "city_pop",
    "dob",
    "lat",
    "long",
    "merch_lat",
    "merch_long",
]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert dataset columns or an age-based form row to model features."""
    required = {
        "trans_date_trans_time",
        "category",
        "amt",
        "city_pop",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if "dob" not in frame.columns and "customer_age" not in frame.columns:
        raise ValueError("Provide either 'dob' or 'customer_age'.")

    timestamps = pd.to_datetime(frame["trans_date_trans_time"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Some transaction date/time values could not be read.")

    values = pd.DataFrame(index=frame.index)
    values["category"] = frame["category"].fillna("__missing__").astype(str)
    values["amt"] = pd.to_numeric(frame["amt"], errors="coerce")
    values["hour"] = timestamps.dt.hour
    values["day_of_week"] = timestamps.dt.dayofweek
    values["city_pop"] = pd.to_numeric(frame["city_pop"], errors="coerce")

    if "customer_age" in frame.columns:
        values["customer_age"] = pd.to_numeric(frame["customer_age"], errors="coerce")
    else:
        birthdays = pd.to_datetime(frame["dob"], errors="coerce")
        if birthdays.isna().any():
            raise ValueError("Some customer birth dates could not be read.")
        values["customer_age"] = (
            timestamps.dt.year
            - birthdays.dt.year
            - (
                (timestamps.dt.month < birthdays.dt.month)
                | (
                    (timestamps.dt.month == birthdays.dt.month)
                    & (timestamps.dt.day < birthdays.dt.day)
                )
            ).astype(int)
        )

    latitude = pd.to_numeric(frame["lat"], errors="coerce")
    longitude = pd.to_numeric(frame["long"], errors="coerce")
    merchant_latitude = pd.to_numeric(frame["merch_lat"], errors="coerce")
    merchant_longitude = pd.to_numeric(frame["merch_long"], errors="coerce")
    lat1 = np.radians(latitude)
    lat2 = np.radians(merchant_latitude)
    delta_lat = lat2 - lat1
    delta_lon = np.radians(merchant_longitude - longitude)
    haversine = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    )
    values["distance_km"] = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))

    if values[MODEL_FEATURES].isna().any().any():
        raise ValueError("Some amount, population, age, or location values are missing or invalid.")
    return values[MODEL_FEATURES]
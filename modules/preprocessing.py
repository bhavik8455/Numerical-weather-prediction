import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_and_preview(uploaded_file):
    df = pd.read_csv(uploaded_file)
    return df


def enrich_dataframe(df):
    data = df.copy()
    data.columns = [c.strip().upper() for c in data.columns]

    # Date features
    if "DATE" in data.columns:
        data["DATE"] = pd.to_datetime(data["DATE"], errors="coerce")
        data["MONTH"] = data["DATE"].dt.month
        data["DAY_OF_YEAR"] = data["DATE"].dt.dayofyear
        data["YEAR"] = data["DATE"].dt.year
        data["SEASON"] = data["MONTH"].map({
            12: 0, 1: 0, 2: 0,
            3: 1, 4: 1, 5: 1,
            6: 2, 7: 2, 8: 2,
            9: 3, 10: 3, 11: 3
        })

    # Encode RAIN (True/False → 1/0)
    if "RAIN" in data.columns:
        data["RAIN_ENCODED"] = data["RAIN"].map({True: 1, False: 0, "TRUE": 1, "FALSE": 0}).fillna(0).astype(int)

    # Derived feature
    if "TMAX" in data.columns and "TMIN" in data.columns:
        data["TEMP_RANGE"] = data["TMAX"] - data["TMIN"]

    return data


def get_feature_options(df):
    data = enrich_dataframe(df)
    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    return numeric_cols, data


def preprocess(df, target_col, feature_cols, test_size=0.2):
    data = enrich_dataframe(df)

    valid_features = [f for f in feature_cols if f in data.columns]

    subset = data[valid_features + [target_col]].copy()

    before = len(subset)
    subset.dropna(inplace=True)
    after = len(subset)

    X = subset[valid_features]
    y = subset[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=valid_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=42
    )

    summary = {
        "total_rows": before,
        "dropped_rows": before - after,
        "used_rows": after,
        "features": valid_features,
        "target": target_col,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    return X_train, X_test, y_train, y_test, scaler, summary, data
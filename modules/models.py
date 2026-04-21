import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_metrics(y_test, y_pred):
    return {
        "MAE": round(mean_absolute_error(y_test, y_pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        "R²": round(r2_score(y_test, y_pred), 4),
    }


def train_random_forest(X_train, X_test, y_train, y_test, n_estimators=100):
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, y_pred, get_metrics(y_test, y_pred)


def predict_single(model, scaler, feature_cols, input_dict):
    row = pd.DataFrame([input_dict], columns=feature_cols)
    row_scaled = scaler.transform(row)
    return round(float(model.predict(row_scaled)[0]), 4)
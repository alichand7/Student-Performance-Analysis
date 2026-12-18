from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_preprocessing import load_data, FEATURES

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "performance_model.joblib"

def train_model():
    data = load_data()
    X = data[FEATURES]
    y = data["final_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 2),
        "rmse": round(float(mean_squared_error(y_test, predictions) ** 0.5), 2),
        "r2": round(float(r2_score(y_test, predictions)), 3),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model, metrics

def get_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_model()[0]

def predict_score(study_hours, attendance, previous_score, assignments, sleep_hours):
    model = get_model()
    row = pd.DataFrame([{
        "study_hours_per_day": study_hours,
        "attendance_percentage": attendance,
        "previous_score": previous_score,
        "assignments_completed": assignments,
        "sleep_hours": sleep_hours,
    }])
    return float(model.predict(row)[0])

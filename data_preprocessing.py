from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "student_performance.csv"

FEATURES = [
    "study_hours_per_day",
    "attendance_percentage",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
]

def load_data(path=DATA_PATH):
    """Load the student dataset and apply basic data cleaning."""
    data = pd.read_csv(path)
    data = data.drop_duplicates()
    for col in FEATURES + ["final_score"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].fillna(data[col].median())
    return data

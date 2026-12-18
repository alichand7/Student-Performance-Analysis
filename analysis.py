import pandas as pd

def summary_metrics(data):
    return {
        "total_students": int(len(data)),
        "average_score": round(float(data["final_score"].mean()), 2),
        "average_attendance": round(float(data["attendance_percentage"].mean()), 2),
        "average_study_hours": round(float(data["study_hours_per_day"].mean()), 2),
        "pass_percentage": round(float((data["final_score"] >= 40).mean() * 100), 2),
    }

def performance_category(score):
    if score >= 75:
        return "Excellent"
    if score >= 60:
        return "Good"
    if score >= 40:
        return "Average"
    return "Needs Improvement"

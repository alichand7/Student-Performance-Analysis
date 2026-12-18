import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from data_preprocessing import load_data, FEATURES
from analysis import summary_metrics, performance_category
from prediction import train_model, predict_score

st.set_page_config(page_title="Student Performance Analytics", page_icon="🎓", layout="wide")
st.title("🎓 Student Performance Analysis & Prediction System")
st.caption("A Machine Learning-based academic performance analytics dashboard")

data = load_data()
metrics = summary_metrics(data)

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Select a section", ["Dashboard", "Student Prediction", "Dataset", "About Project"])

if page == "Dashboard":
    st.subheader("Academic Performance Overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Students", metrics["total_students"])
    c2.metric("Average Score", f'{metrics["average_score"]}/100')
    c3.metric("Average Attendance", f'{metrics["average_attendance"]}%')
    c4.metric("Pass Percentage", f'{metrics["pass_percentage"]}%')

    left,right = st.columns(2)
    with left:
        st.markdown("**Final Score Distribution**")
        fig, ax = plt.subplots()
        ax.hist(data["final_score"], bins=15, edgecolor="black")
        ax.set_xlabel("Final score")
        ax.set_ylabel("Number of students")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Study Hours vs Final Score**")
        fig, ax = plt.subplots()
        ax.scatter(data["study_hours_per_day"], data["final_score"], alpha=0.65)
        ax.set_xlabel("Study hours per day")
        ax.set_ylabel("Final score")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Performance Categories**")
    chart_data = data.copy()
    chart_data["category"] = chart_data["final_score"].apply(performance_category)
    counts = chart_data["category"].value_counts()
    st.bar_chart(counts)
    st.info("Note: This project uses a sample synthetic dataset for demonstration. Replace it with authorized institutional data for real analysis.")

elif page == "Student Prediction":
    st.subheader("Predict a Student's Final Score")
    st.write("Enter student details. The trained Random Forest model will estimate the final score.")
    with st.form("prediction_form"):
        a,b = st.columns(2)
        with a:
            study = st.slider("Study hours per day", 0.0, 12.0, 4.0, 0.5)
            attendance = st.slider("Attendance (%)", 0, 100, 75)
            previous = st.slider("Previous score", 0, 100, 60)
        with b:
            assignments = st.slider("Assignments completed (out of 10)", 0, 10, 7)
            sleep = st.slider("Sleep hours per day", 0.0, 12.0, 7.0, 0.5)
        submitted = st.form_submit_button("Predict Performance")
    if submitted:
        score = max(0, min(100, predict_score(study, attendance, previous, assignments, sleep)))
        st.metric("Predicted Final Score", f"{score:.1f}/100")
        st.success(f"Performance category: {performance_category(score)}")
        if attendance < 75:
            st.warning("Suggestion: Improve attendance and attend classes regularly.")
        if study < 3:
            st.warning("Suggestion: Create a consistent daily study schedule.")
        if assignments < 6:
            st.warning("Suggestion: Complete pending assignments and practice regularly.")
        if attendance >= 75 and study >= 3 and assignments >= 6:
            st.info("Suggestion: Maintain the current routine and revise weak topics.")

elif page == "Dataset":
    st.subheader("Student Dataset")
    st.write(f"Rows: {len(data)} | Columns: {len(data.columns)}")
    st.dataframe(data, use_container_width=True)
    csv = data.to_csv(index=False).encode("utf-8")
    st.download_button("Download dataset as CSV", csv, "student_performance.csv", "text/csv")

else:
    st.subheader("About the Project")
    st.markdown("""
    **Objective:** Analyze student academic data and estimate final performance using Machine Learning.

    **Technology Stack**
    - Python: Core programming language
    - Pandas and NumPy: Data handling
    - Matplotlib: Data visualization
    - Scikit-learn: Random Forest regression model
    - Streamlit: Interactive web dashboard

    **Input features:** Study hours, attendance, previous score, completed assignments, and sleep hours.

    **Output:** Estimated final score and a performance category.

    **Important limitation:** Predictions are educational estimates based on the sample dataset, not guaranteed outcomes or official academic decisions.
    """)
    if st.button("Train / Retrain Machine Learning Model"):
        with st.spinner("Training model..."):
            _, result = train_model()
        st.success(f'Model trained. MAE: {result["mae"]}, RMSE: {result["rmse"]}, R²: {result["r2"]}')

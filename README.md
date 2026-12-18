# Student Performance Analysis & Prediction System

A beginner-to-intermediate B.Tech CSE project that analyzes student academic data and estimates final scores using a Random Forest regression model.

## Features
- Student performance dashboard
- Average marks, attendance and pass percentage
- Score distribution and study-hours visualization
- ML-based final-score prediction
- Performance categories and improvement suggestions
- Dataset preview and CSV download

## Technology Stack
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Streamlit, Joblib.

## Project Structure
```text
Student-Performance-Analysis/
├── dataset/student_performance.csv
├── models/
├── notebooks/
├── screenshots/
├── src/
│   ├── data_preprocessing.py
│   ├── analysis.py
│   └── prediction.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup (Windows)
1. Install Python 3.11 or newer.
2. Extract the project ZIP and open the folder in VS Code.
3. Open the terminal in the project folder.
4. Create and activate a virtual environment:

```bash
python -m venv venv
venv\\Scripts\\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the dashboard:

```bash
streamlit run app.py
```

The app will open in your browser, usually at `http://localhost:8501`.

## Dataset
The included CSV contains 300 **synthetic demonstration records**. It is not real student information. The features are study hours, attendance, previous score, assignments completed, and sleep hours. The target is final score.

## Machine Learning
A Random Forest Regressor is trained using an 80/20 train-test split. Evaluation metrics include MAE, RMSE, and R². The model is saved locally in `models/` after training.

## Important Note
This project is an academic demonstration. Model output is an estimate and must not be used as the sole basis for grading, admission, scholarships, or other high-impact decisions. Results depend on dataset quality and representativeness.

## Author
Add your name, college name, department, enrollment number, and academic session before submission.

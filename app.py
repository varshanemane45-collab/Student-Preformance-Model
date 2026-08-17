import streamlit as st
import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

# -----------------------------
# Load dataset and train model
# -----------------------------

data = pd.read_csv(r"D:\projects\Performance\student_performance_100_records.csv")

X = data[
    [
        "Attendance",
        "Assignment Score",
        "Previous Semester Score",
        "Backlogs",
        "Assessment Marks",
        "Study Hours",
        "Participation Activity"
    ]
]

y = data["Student Performance"]

model = LinearRegression()
model.fit(X, y)


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction System")
st.write("Enter student details to predict the performance score.")

st.divider()


# Attendance
attendance = st.number_input(
    "Attendance (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0,
    step=0.1
)

# Assignment Score
assignment_score = st.number_input(
    "Assignment Score",
    min_value=0.0,
    max_value=100.0,
    value=50.0,
    step=1.0
)

# Previous Semester Score
previous_score = st.number_input(
    "Previous Semester Score",
    min_value=0.0,
    max_value=100.0,
    value=60.0,
    step=1.0
)

# Backlogs
backlogs = st.number_input(
    "Backlogs",
    min_value=0,
    max_value=20,
    value=0,
    step=1
)

# Assessment Marks
assessment_marks = st.number_input(
    "Assessment Marks",
    min_value=0.0,
    max_value=100.0,
    value=60.0,
    step=1.0
)

# Study Hours
study_hours = st.number_input(
    "Study Hours per Day",
    min_value=0.0,
    max_value=24.0,
    value=2.0,
    step=0.1
)

# Participation Activity
participation = st.number_input(
    "Participation Activity",
    min_value=0.0,
    max_value=100.0,
    value=30.0,
    step=1.0
)


st.divider()


# -----------------------------
# Prediction
# -----------------------------

if st.button("🔮 Predict Performance", use_container_width=True):

    input_data = pd.DataFrame(
        [[
            attendance,
            assignment_score,
            previous_score,
            backlogs,
            assessment_marks,
            study_hours,
            participation
        ]],
        columns=[
            "Attendance",
            "Assignment Score",
            "Previous Semester Score",
            "Backlogs",
            "Assessment Marks",
            "Study Hours",
            "Participation Activity"
        ]
    )

    prediction = model.predict(input_data)[0]

    # Keep prediction between 0 and 100
    prediction = max(0, min(100, prediction))

    st.success(
        f"🎯 Predicted Student Performance: **{prediction:.2f}**"
    )

    # Performance category
    if prediction >= 75:
        st.balloons()
        st.success("🏆 Performance Level: Excellent")

    elif prediction >= 60:
        st.info("👍 Performance Level: Good")

    elif prediction >= 40:
        st.warning("⚠️ Performance Level: Average")

    else:
        st.error("❌ Performance Level: Needs Improvement")

import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model/student_performance_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

# Application heading
st.title("Student Performance Prediction")

st.write(
    "Enter student details to predict their final examination marks."
)

st.divider()

# Student details
st.subheader("Enter Student Details")

# Student ID
student_id = st.number_input(
    "Student ID",
    min_value=1,
    max_value=10000,
    value=101,
    step=1
)

# Study hours
study_hours = st.number_input(
    "Study Hours Per Day",
    min_value=0.0,
    max_value=24.0,
    value=5.0,
    step=0.5
)

# Attendance
attendance = st.number_input(
    "Attendance Percentage",
    min_value=0,
    max_value=100,
    value=85,
    step=1
)

# Previous marks
previous_marks = st.number_input(
    "Previous Exam Marks",
    min_value=0,
    max_value=100,
    value=70,
    step=1
)

# Assignment score
assignment_score = st.number_input(
    "Assignment Score",
    min_value=0,
    max_value=100,
    value=75,
    step=1
)

# Sleep hours
sleep_hours = st.number_input(
    "Sleep Hours Per Day",
    min_value=0.0,
    max_value=24.0,
    value=7.0,
    step=0.5
)

# Extracurricular activities
extracurricular = st.selectbox(
    "Extracurricular Activities",
    ["Yes", "No"]
)

st.divider()

# Prediction button
if st.button(
    "Predict Student Performance",
    type="primary"
):

    # Create input dataframe
    input_data = pd.DataFrame({

        "student_id": [student_id],

        "study_hours": [study_hours],

        "attendance": [attendance],

        "previous_marks": [previous_marks],

        "assignment_score": [assignment_score],

        "sleep_hours": [sleep_hours],

        "extracurricular": [extracurricular]

    })

    # Predict student performance
    prediction = model.predict(input_data)[0]

    # Keep predicted marks within 0-100
    prediction = max(0, min(100, prediction))

    # Display result
    st.success("Prediction Completed Successfully!")

    st.subheader("Student Performance Result")

    st.metric(
        label="Predicted Final Marks",
        value=f"{prediction:.2f} / 100"
    )

    # Progress bar
    st.progress(prediction / 100)

    st.info(
        "This is an educational Machine Learning prediction, "
        "not a guaranteed academic result."
    )

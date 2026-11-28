"""Streamlit interface for the student performance prediction demo."""

import pandas as pd
import streamlit as st

from student_performance import FEATURES, generate_demo_data, train_model

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("Student Performance Predictor")
st.write(
    "Estimate a student's final score from study habits and previous performance. "
    "This is an educational demo, not a basis for academic decisions."
)
st.info(
    "The built-in training data is synthetic. Predictions are examples only and "
    "are not validated for real students."
)


@st.cache_resource
def get_demo_model():
    return train_model(generate_demo_data())


model, metrics = get_demo_model()
left, middle, right = st.columns(3)
left.metric("Holdout MAE", f"{metrics['mae']:.1f} points")
middle.metric("Holdout RMSE", f"{metrics['rmse']:.1f} points")
right.metric("Holdout R²", f"{metrics['r2']:.2f}")

st.subheader("Enter student information")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        study_hours = st.number_input(
            "Study hours per week", min_value=0.0, max_value=80.0, value=10.0
        )
        attendance = st.number_input(
            "Attendance (%)", min_value=0.0, max_value=100.0, value=85.0
        )
        previous_score = st.number_input(
            "Previous score (0-100)", min_value=0.0, max_value=100.0, value=70.0
        )
    with col2:
        assignment_completion = st.number_input(
            "Assignments completed (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
        )
        sleep_hours = st.number_input(
            "Average sleep hours per night", min_value=0.0, max_value=16.0, value=8.0
        )
    submitted = st.form_submit_button("Predict final score")

if submitted:
    student = pd.DataFrame(
        [
            [
                study_hours,
                attendance,
                previous_score,
                assignment_completion,
                sleep_hours,
            ]
        ],
        columns=FEATURES,
    )
    score = float(model.predict(student)[0])
    score = min(100.0, max(0.0, score))
    st.success(f"Estimated final score: **{score:.1f} / 100**")

with st.expander("About the model"):
    st.write(
        "A Random Forest regression model learns patterns from generated demo "
        "records. Holdout metrics describe performance on that synthetic dataset "
        "only. Uploading or training on real data is not implemented in this demo."
    )

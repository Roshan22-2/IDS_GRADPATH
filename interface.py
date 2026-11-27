
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="GradPath", page_icon="🎓", layout="centered")

model = joblib.load("gradpath_model.pkl")

st.title("🎓 GradPath")
st.subheader("University Admission Probability Predictor")
st.write("Predict your admission chances using academic performance and research experience.")

st.divider()

st.header("Student Academic Details")

gre = st.slider("GRE Score", 0, 340, 300)
toefl = st.slider("TOEFL Score", 0, 120, 100)
cgpa = st.slider("CGPA", 0.0, 10.0, 8.0, 0.1)
research = st.radio("Research Experience", ["Yes", "No"])

if st.button("Predict Admission Probability", use_container_width=True):

    data = pd.DataFrame([{
        "gre_score": gre,
        "toefl_score": toefl,
        "cgpa": cgpa,
        "research": 1 if research == "Yes" else 0
    }])

    prediction = model.predict(data)[0]

    st.divider()
    st.header("Admission Prediction")

    if 0 <= prediction <= 1:
        st.metric("Estimated Admission Probability", f"{prediction * 100:.2f}%")
        st.progress(float(prediction))

        if prediction >= 0.75:
            st.success("High estimated admission probability")
        elif prediction >= 0.50:
            st.info("Moderate estimated admission probability")
        else:
            st.warning("Low estimated admission probability")
    else:
        st.warning(f"Model output: {prediction:.4f}")
        st.write("The prediction falls outside the valid probability range.")

    st.caption("This estimate is based on historical admission data. It does not guarantee admission.")

st.divider()
st.caption("GradPath | Multiple Linear Regression | Introduction to Data Science")

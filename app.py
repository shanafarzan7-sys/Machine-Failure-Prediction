import streamlit as st
import pandas as pd
import joblib

# Load trained model and columns
model = joblib.load("rf_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Page configuration
st.set_page_config(
    page_title="Machine Failure Prediction",
    page_icon="🏭",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #F7F8F2;
}
h1 {
    color: #315B45;
}
h2, h3 {
    color: #3D604C;
}
.stButton > button {
    background-color: #477B59;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-size: 17px;
    border: none;
}
.stButton > button:hover {
    background-color: #315B45;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Heading
st.title("🏭 Manufacturing Machine Failure Prediction")

st.markdown(
    "### Predict machine failure using Machine Learning"
)

st.write(
    "Enter the machine operating conditions below "
    "to predict whether the machine is likely to fail."
)

st.divider()

# Input section
st.subheader("⚙️ Machine Operating Conditions")

col1, col2 = st.columns(2)

with col1:
    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=290.0,
        max_value=310.0,
        value=298.1,
        step=0.1
    )

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=290.0,
        max_value=320.0,
        value=308.6,
        step=0.1
    )

with col2:
    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=500,
        max_value=4000,
        value=1500
    )

    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=100.0,
        value=42.8,
        step=0.1
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        min_value=0,
        max_value=300,
        value=0
    )

st.divider()

# Prediction
if st.button("🔍 Predict Machine Failure", use_container_width=True):

    # Prepare input data
    input_data = pd.DataFrame([{
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    # One-hot encode machine type
    input_data["Type_H"] = int(machine_type == "H")
    input_data["Type_L"] = int(machine_type == "L")
    input_data["Type_M"] = int(machine_type == "M")

    # Match training columns and order
    input_data = input_data.reindex(
        columns=model_columns,
        fill_value=0
    )

    # Make prediction
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    failure_probability = probabilities[
        list(model.classes_).index(1)
    ] * 100

    st.divider()
    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.error("⚠️ Machine Failure Predicted")

        st.write(
            "The model predicts that the machine "
            "may experience a failure."
        )

    else:
        st.success("✅ No Machine Failure Predicted")

        st.write(
            "The model predicts that the machine "
            "is unlikely to fail."
        )

    st.metric(
        "Predicted Failure Probability",
        f"{failure_probability:.2f}%"
    )

    st.progress(float(failure_probability / 100))

    st.caption(
        "Prediction generated using the trained "
        "Random Forest Classification model."
    )

# Footer
st.divider()

st.markdown(
    "<center>Manufacturing Machine Failure Prediction | "
    "Powered by Python, Machine Learning and Streamlit</center>",
    unsafe_allow_html=True
)
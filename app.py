import streamlit as st
import pandas as pd
import joblib
import os

MODEL_DIR = 'ML_Models' 
model_files = {
    "Logistic Regression": os.path.join(MODEL_DIR, "churn_pipeline_logistic_regression.joblib"),
    "Random Forest": os.path.join(MODEL_DIR, "churn_pipeline_random_forest.joblib"),
    "XGBoost": os.path.join(MODEL_DIR, "churn_pipeline_xgboost.joblib"),
}

def load_all_models(files_map):
    """Loads all model pipelines, assuming they exist."""
    loaded_models = {}
    for name, path in files_map.items():
        loaded_models[name] = joblib.load(path)
    return loaded_models

loaded_models = load_all_models(model_files)

st.set_page_config(page_title="Customer Churn Prediction System", layout="wide")
st.title("Customer Churn Prediction System")
st.write("Enter the customer details below to predict their likelihood of churning.")
st.warning(
    f"⚠️ Disclaimer: This system is developed by Pranal Thapa only for educational use of Data Science and Machine Learning."
    " The results are based on algorithms and are NOT to be used for actual business strategy or customer intervention without further validation."
)

st.subheader("Customer Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Account")
    tenure = st.slider("Tenure (Months)", 0, 72, 24)
    contract_length = st.selectbox("Contract Length", ['Month-to-month', 'One Year', 'Two Year'])
    total_spend = st.number_input("Total Spend ($)", min_value=0.0, max_value=10000.0, value=500.0, step=10.0)
    
with col2:
    st.subheader("Usage")
    age = st.slider("Age", 18, 80, 45)
    gender = st.selectbox("Gender", ['Male', 'Female'])
    usage_frequency = st.number_input("Usage Frequency (Days/Month)", 0, 31, 15)
    payment_delay = st.number_input("Payment Delay (Days)", 0, 90, 5)

with col3:
    st.subheader("Support & Others")
    support_calls = st.number_input("Support Calls (Last 6 Months)", 0, 10, 1)
    last_interaction = st.number_input("Last Interaction (Days Ago)", 0, 180, 30)
    subscription_type = st.selectbox("Subscription Type", ['Basic', 'Standard', 'Premium'])
    
input_data_dict = {
    'Age': age,
    'Gender': gender,
    'Tenure': tenure,
    'Usage Frequency': usage_frequency,
    'Support Calls': support_calls,
    'Payment Delay': payment_delay,
    'Subscription Type': subscription_type,
    'Contract Length': contract_length,
    'Total Spend': total_spend,
    'Last Interaction': last_interaction
}
input_data = pd.DataFrame([input_data_dict])


st.write("---")
st.subheader("Model Selection and Prediction")

model_choice = st.selectbox("Select Model", list(loaded_models.keys()), index=2) # Default to XGBoost

if st.button("Predict Churn"):
    with st.spinner(f"Predicting with {model_choice}..."):
        pipeline = loaded_models[model_choice] 
        
        prediction = pipeline.predict(input_data)
        probability = pipeline.predict_proba(input_data)[:, 1]

        st.write("---")
        st.subheader("Prediction Result")
        
        churn_probability_percent = probability[0] * 100
        
        if prediction[0] == 1:
            st.error(f" **HIGH RISK:** The customer is predicted to **CHURN**.")
            st.metric("Churn Probability", f"{churn_probability_percent:.2f}%", delta_color="inverse")
        else:
            st.success(f" **LOW RISK:** The customer is predicted **NOT to Churn**.")
            st.metric("Churn Probability", f"{churn_probability_percent:.2f}%")
            
        st.info(f"Result calculated by the **{model_choice}** pipeline.")
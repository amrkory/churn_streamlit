import streamlit as st
import pandas as pd
import joblib

# ================== Load Model & Scaler ==================
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = model.feature_names_in_

# ================== User Input ==================
def user_input_features():
    CreditScore = st.number_input('Credit Score', min_value=300, max_value=850, value=600)
    Geography = st.selectbox('Geography', ['France', 'Spain', 'Germany'])
    Gender = st.selectbox('Gender', ['Male', 'Female'])
    Age = st.number_input('Age', min_value=18, max_value=100, value=40)
    Tenure = st.number_input('Tenure', min_value=0, max_value=10, value=3)
    Balance = st.number_input('Balance', min_value=0.0, value=50000.0)
    NumOfProducts = st.number_input('Num Of Products', min_value=1, max_value=4, value=2)
    HasCrCard = st.selectbox('Has Credit Card', [0, 1])
    IsActiveMember = st.selectbox('Is Active Member', [0, 1])
    EstimatedSalary = st.number_input('Estimated Salary', min_value=0.0, value=60000.0)
    Complain = st.selectbox('Complain', [0, 1])
    SatisfactionScore = st.selectbox('Satisfaction Score', [1, 2, 3, 4, 5])
    CardType = st.selectbox('Card Type', ['DIAMOND', 'GOLD', 'SILVER', 'PLATINUM'])
    PointEarned = st.number_input('Point Earned', min_value=0, value=400)

    data = {
        'CreditScore': [CreditScore],
        'Geography': [Geography],
        'Gender': [Gender],
        'Age': [Age],
        'Tenure': [Tenure],
        'Balance': [Balance],
        'NumOfProducts': [NumOfProducts],
        'HasCrCard': [HasCrCard],
        'IsActiveMember': [IsActiveMember],
        'EstimatedSalary': [EstimatedSalary],
        'Complain': [Complain],
        'Satisfaction Score': [SatisfactionScore],
        'Card Type': [CardType],
        'Point Earned': [PointEarned]
    }

    return pd.DataFrame(data)

# ================== App UI ==================
st.title('🔮 Churn Prediction App')

input_df = user_input_features()

# ================== Predict Button ==================
if st.button('Predict'):
    # Encoding
    input_encoded = pd.get_dummies(input_df)
    
    # Align Columns
    for col in feature_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    input_encoded = input_encoded[feature_columns]

    # Scaling
    input_scaled = pd.DataFrame(
        scaler.transform(input_encoded),
        columns=feature_columns
    )

    # Prediction
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)

    # Output
    st.subheader('📌 Prediction Result')
    if prediction[0] == 1:
        st.error('🚨 Customer is likely to EXIT')
    else:
        st.success('✅ Customer is likely to STAY')

    st.subheader('📊 Prediction Probability')
    st.write(f"Stay: {prediction_proba[0][0]:.2%}")
    st.write(f"Exit: {prediction_proba[0][1]:.2%}")

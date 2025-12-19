import streamlit as st
import pandas as pd
import joblib

# ================== Page Config ==================
st.set_page_config(
    page_title="Churn Prediction App",
    page_icon="🔮",
    layout="wide",
)

# ================== Custom CSS ==================
st.markdown("""
<style>
/* Global */
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
h1, h2, h3 { font-weight: 800; letter-spacing: -0.5px; }
.small-note { color: rgba(250,250,250,0.75); font-size: 0.9rem; }

/* Cards */
.card {
  border: 1px solid rgba(255,255,255,0.12);
  background: rgba(255,255,255,0.06);
  border-radius: 18px;
  padding: 18px 18px;
  box-shadow: 0 18px 40px rgba(0,0,0,0.25);
}
.card-title { font-size: 1.1rem; font-weight: 800; margin-bottom: 8px; }
.badge {
  display: inline-block;
  padding: 6px 10px;
  border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.16);
  background: rgba(255,255,255,0.08);
  font-weight: 700;
  font-size: 0.85rem;
}

/* Button */
div.stButton > button {
  width: 100%;
  border-radius: 14px;
  padding: 0.9rem 1.1rem;
  font-weight: 800;
  border: 0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  border-right: 1px solid rgba(255,255,255,0.10);
}
</style>
""", unsafe_allow_html=True)

# ================== Load Model & Scaler ==================
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = model.feature_names_in_

# ================== Header ==================
st.title("🔮 Churn Prediction App")
st.write("Predict whether a bank customer will **STAY** or **EXIT** based on customer profile.")
st.markdown('<span class="badge">Streamlit • ML • Classification</span>', unsafe_allow_html=True)
st.write("")

# ================== User Input (Sidebar) ==================
st.sidebar.header("🧾 Customer Inputs")

def user_input_features():
    CreditScore = st.sidebar.number_input('Credit Score', min_value=300, max_value=850, value=600)
    Geography = st.sidebar.selectbox('Geography', ['France', 'Spain', 'Germany'])
    Gender = st.sidebar.selectbox('Gender', ['Male', 'Female'])
    Age = st.sidebar.number_input('Age', min_value=18, max_value=100, value=40)
    Tenure = st.sidebar.number_input('Tenure', min_value=0, max_value=10, value=3)
    Balance = st.sidebar.number_input('Balance', min_value=0.0, value=50000.0, step=1000.0)
    NumOfProducts = st.sidebar.number_input('Num Of Products', min_value=1, max_value=4, value=2)
    HasCrCard = st.sidebar.selectbox('Has Credit Card', [0, 1])
    IsActiveMember = st.sidebar.selectbox('Is Active Member', [0, 1])
    EstimatedSalary = st.sidebar.number_input('Estimated Salary', min_value=0.0, value=60000.0, step=1000.0)
    Complain = st.sidebar.selectbox('Complain', [0, 1])
    SatisfactionScore = st.sidebar.selectbox('Satisfaction Score', [1, 2, 3, 4, 5])
    CardType = st.sidebar.selectbox('Card Type', ['DIAMOND', 'GOLD', 'SILVER', 'PLATINUM'])
    PointEarned = st.sidebar.number_input('Point Earned', min_value=0, value=400)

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

input_df = user_input_features()

# ================== Main Layout ==================
col1, col2 = st.columns([1.05, 0.95], gap="large")

with col1:
    st.markdown('<div class="card"><div class="card-title">📥 Current Inputs</div>', unsafe_allow_html=True)
    st.dataframe(input_df, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.write("")
    predict_btn = st.button("🚀 Predict", use_container_width=True)

with col2:
    st.markdown('<div class="card"><div class="card-title">📌 Result</div>', unsafe_allow_html=True)

    if not predict_btn:
        st.info("Fill inputs from the sidebar, then click **Predict**.")
        st.markdown('<p class="small-note">Tip: Try changing Geography / Age / Balance and observe probability shift.</p>', unsafe_allow_html=True)
    else:
        # ===== Encoding =====
        input_encoded = pd.get_dummies(input_df)

        # ===== Align Columns =====
        for col in feature_columns:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        input_encoded = input_encoded[feature_columns]

        # ===== Scaling =====
        input_scaled = pd.DataFrame(
            scaler.transform(input_encoded),
            columns=feature_columns
        )

        # ===== Prediction =====
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)

        stay = float(prediction_proba[0][0])
        exit_ = float(prediction_proba[0][1])

        if prediction[0] == 1:
            st.error("🚨 Customer is likely to **EXIT**")
        else:
            st.success("✅ Customer is likely to **STAY**")

        st.write("")
        st.subheader("📊 Probability")
        st.write(f"Stay: **{stay:.2%}**")
        st.progress(stay)
        st.write(f"Exit: **{exit_:.2%}**")
        st.progress(exit_)

    st.markdown('</div>', unsafe_allow_html=True)

st.write("")
st.caption("© Churn Prediction App • Streamlit UI enhanced")

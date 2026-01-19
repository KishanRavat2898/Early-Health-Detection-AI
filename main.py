import streamlit as st
import joblib
import matplotlib.pyplot as plt
import pandas as pd   # ✅ ADDED (IMPORTANT)

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Moonshot Health AI",
    page_icon="🧠",
    layout="wide"
)

# ================= LOAD MODELS =================
diabetes_model = joblib.load("diabetes_model.pkl")
heart_model = joblib.load("heart_model.pkl")
ckd_model = joblib.load("ckd_model.pkl")

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("## 🧠 Moonshot Health AI")
    st.caption("Early Disease Risk Prediction System")
    st.divider()
    st.markdown("### 🧪 Models")
    st.markdown("- 🩸 Diabetes")
    st.markdown("- ❤️ Heart Disease")
    st.markdown("- 🧪 Kidney Disease")
    st.divider()
    st.info("⚠ Academic / Educational Use Only")

# ================= HELPERS =================
def show_result(title, pred, prob):
    st.subheader(title)

    col1, col2 = st.columns(2)
    with col1:
        if pred == 1:
            st.error("⚠ High Risk Detected")
        else:
            st.success("✅ Low Risk Detected")

    with col2:
        st.metric("Risk Probability", f"{prob*100:.2f}%")

    st.progress(int(prob * 100))

def risk_gauge(prob):
    fig, ax = plt.subplots(figsize=(6, 1.8))
    ax.barh(["Risk"], [prob * 100])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Risk Percentage")
    st.pyplot(fig)

def align_features(df, model):
    return df[model.feature_names_in_]


# ================= HERO =================
st.markdown(
    """
    <h1 style="text-align:center;">🩺 Moonshot Health AI</h1>
    <p style="text-align:center; color:gray;">
    Accurate Multi-Disease Risk Prediction System
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ================= TABS =================
tab1, tab2, tab3 = st.tabs(
    ["🩸 Diabetes", "❤️ Heart Disease", "🧪 Kidney Disease"]
)

# ==================================================
# 🩸 DIABETES (8 FEATURES – CORRECT + WARNING FIXED)
# ==================================================
with tab1:
    st.subheader("Diabetes Risk Assessment")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, value=0, key="dia_preg")
        glucose = st.number_input("Glucose", min_value=0.0, value=90.0, key="dia_glu")
    with col2:
        bp = st.number_input("Blood Pressure", min_value=0.0, value=70.0, key="dia_bp")
        skin = st.number_input("Skin Thickness", min_value=0.0, value=20.0, key="dia_skin")
    with col3:
        insulin = st.number_input("Insulin", min_value=0.0, value=85.0, key="dia_ins")
        bmi = st.number_input("BMI", min_value=0.0, value=22.5, key="dia_bmi")
    with col4:
        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            value=0.2,
            key="dia_dpf"
        )
        age = st.number_input("Age", min_value=1, value=25, key="dia_age")

    if st.button("🔍 Predict Diabetes Risk", key="dia_predict"):
        X = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": bp,
            "SkinThickness": skin,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age
        }])

        with st.spinner("Running ML inference..."):
            pred = diabetes_model.predict(X)[0]
            prob = diabetes_model.predict_proba(X)[0][1]

        show_result("Diabetes Result", pred, prob)
        risk_gauge(prob)

# ==================================================
# ❤️ HEART DISEASE (10 FEATURES – WARNING FIXED)
# ==================================================
with tab2:
    st.subheader("Heart Disease Risk Assessment")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        age = st.number_input("Age", min_value=1, key="heart_age")
        sex = st.selectbox("Sex (0=Female, 1=Male)", [0, 1], key="heart_sex")
    with col2:
        cp = st.number_input("Chest Pain Type (cp)", min_value=0, key="heart_cp")
        trestbps = st.number_input("Resting Blood Pressure", min_value=0.0, key="heart_trestbps")
    with col3:
        chol = st.number_input("Cholesterol", min_value=0.0, key="heart_chol")
        thalach = st.number_input("Max Heart Rate Achieved", min_value=0.0, key="heart_thalach")
    with col4:
        exang = st.selectbox("Exercise Induced Angina (0/1)", [0, 1], key="heart_exang")
        oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, key="heart_oldpeak")
    with col5:
        slope = st.number_input("Slope of ST Segment", min_value=0, key="heart_slope")
        ca = st.number_input("Number of Major Vessels (ca)", min_value=0, key="heart_ca")

    if st.button("🔍 Predict Heart Disease Risk", key="heart_predict"):
        X = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca
        }])

        with st.spinner("Running ML inference..."):
            pred = heart_model.predict(X)[0]
            prob = heart_model.predict_proba(X)[0][1]

        show_result("Heart Disease Result", pred, prob)
        risk_gauge(prob)



# ==================================================
# 🧪 CKD (22 FEATURES – WARNING FIXED)
# ==================================================
with tab3:
    st.subheader("Chronic Kidney Disease Risk Assessment")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        age = st.number_input("Age", min_value=1, key="ckd_age")
        bp = st.number_input("Blood Pressure", min_value=0.0, key="ckd_bp")
    with col2:
        sg = st.number_input("Specific Gravity", min_value=1.000, max_value=1.030, value=1.020, key="ckd_sg")
        al = st.number_input("Albumin", min_value=0.0, max_value=5.0, value=0.0, key="ckd_al")
    with col3:
        sc = st.number_input("Serum Creatinine", min_value=0.1, value=0.9, key="ckd_sc")
        hemo = st.number_input("Hemoglobin", min_value=1.0, value=14.0, key="ckd_hemo")
    with col4:
        ane = st.selectbox("Anemia (0=No, 1=Yes)", [0, 1], index=0, key="ckd_ane")
        pe = st.selectbox("Pedal Edema (0=No, 1=Yes)", [0, 1], index=0, key="ckd_pe")

    if st.button("🔍 Predict CKD Risk", key="ckd_predict"):
        X = pd.DataFrame([{
            "age": age,
            "bp": bp,
            "sg": sg,
            "al": al,
            "su": 0,
            "pc": 0,
            "pcc": 0,
            "ba": 0,
            "bgr": 110,
            "bu": 30,
            "sc": sc,
            "sod": 140,
            "pot": 4.2,
            "hemo": hemo,
            "pcv": 45,
            "wc": 8000,
            "htn": 0,
            "dm": 0,
            "cad": 0,
            "appet": 1,
            "ane": ane,
            "pe": pe
        }])

        # align order exactly as trained
        X = align_features(X, ckd_model)

        with st.spinner("Running ML inference..."):
            pred = ckd_model.predict(X)[0]
            prob = ckd_model.predict_proba(X)[0][1]

        show_result("CKD Result", pred, prob)
        risk_gauge(prob)




# ================= FOOTER =================
st.markdown(
    "<hr><center><small>Moonshot Project • AI for Preventive Healthcare</small></center>",
    unsafe_allow_html=True
)

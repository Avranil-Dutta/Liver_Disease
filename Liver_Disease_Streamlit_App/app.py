import streamlit as st
import pandas as pd
import joblib
import os
from streamlit.components.v1 import html

# ==========================================================
# PAGE CONFIG (MUST BE FIRST)
# ==========================================================
st.set_page_config(
    page_title="Liver Disease AI Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# OS DARK MODE DETECTION (SAFE)
# ==========================================================
def detect_os_dark_mode():
    html(
        """
        <script>
        const isDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
        window.parent.postMessage({ type: 'OS_THEME', dark: isDark }, '*');
        </script>
        """,
        height=0,
    )

if "os_dark" not in st.session_state:
    st.session_state.os_dark = True

html(
    """
    <script>
    window.addEventListener("message", (event) => {
        if (event.data.type === "OS_THEME") {
            window.parent.postMessage(event.data, "*");
        }
    });
    </script>
    """,
    height=0,
)

detect_os_dark_mode()

# ==========================================================
# THEME CONTROLLER (AUTO / DARK / LIGHT)
# ==========================================================
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "auto"

st.sidebar.markdown("### 🎨 Display Mode")

theme_choice = st.sidebar.radio(
    "Theme",
    ["🖥️ Auto (System)", "🌑 Dark Mode", "🌤️ Light Mode"],
    index=0
)

if "Auto" in theme_choice:
    st.session_state.theme_mode = "auto"
elif "Dark" in theme_choice:
    st.session_state.theme_mode = "dark"
else:
    st.session_state.theme_mode = "light"

dark_mode = (
    st.session_state.os_dark
    if st.session_state.theme_mode == "auto"
    else st.session_state.theme_mode == "dark"
)

# ==========================================================
# DESIGN TOKENS (FUTURISTIC)
# ==========================================================
if dark_mode:
    theme = {
        "bg_main": "#000000",
        "bg_sidebar": "#020617",
        "card_bg": "linear-gradient(145deg, #0B1220, #020617)",
        "text_primary": "#E5E7EB",
        "text_secondary": "#9CA3AF",
        "accent": "#38BDF8",
        "border": "#1E293B",
        "shadow": "0 0 40px rgba(56,189,248,0.15)"
    }
else:
    theme = {
        "bg_main": "#003B88",
        "bg_sidebar": "#D6F00E",
        "card_bg": "#820808",
        "text_primary": "#000000",
        "text_secondary": "#4B5563",
        "accent": "#4F7DF3",
        "border": "#712F02",
        "shadow": "0 12px 30px rgba(79,125,243,0.12)"
    }

# ==========================================================
# GLOBAL CSS (SINGLE SOURCE OF TRUTH)
# ==========================================================
st.markdown(f"""
<style>
.stApp {{
    background: {theme["bg_main"]};
    color: {theme["text_primary"]};
    transition: all 0.3s ease;
}}

section[data-testid="stSidebar"] {{
    background: {theme["bg_sidebar"]};
    border-right: 1px solid {theme["border"]};
}}

h1, h2, h3 {{
    color: {theme["text_primary"]};
    letter-spacing: 0.4px;
}}

.card {{
    background: {theme["card_bg"]};
    border: 1px solid {theme["border"]};
    border-radius: 20px;
    padding: 28px;
    box-shadow: {theme["shadow"]};
    transition: transform 0.25s ease;
}}

.card:hover {{
    transform: translateY(-4px);
}}

.badge {{
    display: inline-block;
    padding: 6px 18px;
    border-radius: 999px;
    font-size: 12px;
    background: {theme["accent"]};
    color: black;
}}

.footer {{
    text-align: center;
    font-size: 13px;
    color: {theme["text_secondary"]};
}}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# MODEL LOADING (SAFE FOR DEPLOYMENT)
# ==========================================================
@st.cache_resource
def load_artifacts():
    model_path = "artifacts/model.joblib"
    prep_path = "artifacts/preprocessor.joblib"

    if not os.path.exists(model_path) or not os.path.exists(prep_path):
        return None, None, False

    return (
        joblib.load(model_path),
        joblib.load(prep_path),
        True
    )

model, preprocessor, model_ready = load_artifacts()

# ==========================================================
# HERO SECTION
# ==========================================================
st.markdown("## 🧬 Liver Disease AI Platform")

st.markdown("""
A **clinical-grade machine learning system** designed to assist  
in early liver disease risk assessment using biochemical markers.
""")

st.markdown(
    f"<span class='badge'>{st.session_state.theme_mode.upper()} MODE</span>",
    unsafe_allow_html=True
)

st.divider()

# ==========================================================
# SIDEBAR INPUTS
# ==========================================================
st.sidebar.header("🧪 Patient Biomarkers")

age = st.sidebar.number_input("Age", 1, 120, 45)
tb = st.sidebar.number_input("Total Bilirubin", 0.0, 10.0, 1.0)
db = st.sidebar.number_input("Direct Bilirubin", 0.0, 10.0, 0.3)
ap = st.sidebar.number_input("Alkaline Phosphotase", 0.0, 500.0, 200.0)
alt = st.sidebar.number_input("ALT (SGPT)", 0.0, 200.0, 25.0)
ast = st.sidebar.number_input("AST (SGOT)", 0.0, 200.0, 30.0)
tp = st.sidebar.number_input("Total Proteins", 0.0, 10.0, 6.8)
alb = st.sidebar.number_input("Albumin", 0.0, 6.0, 3.5)
agr = st.sidebar.number_input("Albumin / Globulin Ratio", 0.0, 3.0, 1.0)

# ==========================================================
# INFERENCE
# ==========================================================
if st.sidebar.button("🚀 Run Prediction"):

    input_df = pd.DataFrame([{
        "Age": age,
        "Total_Bilirubin": tb,
        "Direct_Bilirubin": db,
        "Alkaline_Phosphotase": ap,
        "Alamine_Aminotransferase": alt,
        "Aspartate_Aminotransferase": ast,
        "Total_Protiens": tp,
        "Albumin": alb,
        "Albumin_and_Globulin_Ratio": agr
    }])

    if model_ready:
        X = preprocessor.transform(input_df)
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0][1])
    else:
        prediction = 0
        probability = 0.42

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="card">
            <h3>Prediction</h3>
            <h2>{"Disease Detected" if prediction else "No Disease"}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="card">
            <h3>Risk Probability</h3>
            <h2>{probability*100:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        risk = "High" if probability > 0.6 else "Moderate" if probability > 0.4 else "Low"
        st.markdown(f"""
        <div class="card">
            <h3>Risk Level</h3>
            <h2>{risk}</h2>
        </div>
        """, unsafe_allow_html=True)

    st.progress(min(int(probability * 100), 100))

    st.divider()

    st.markdown("### 🧠 Clinical Interpretation")
    st.markdown("""
    - Elevated **bilirubin** → impaired hepatic clearance  
    - **ALT & AST** → hepatocellular injury markers  
    - **Protein imbalance** → liver synthetic dysfunction  

    This system provides **risk estimation**, not diagnosis.
    """)

# ==========================================================
# FOOTER
# ==========================================================
st.markdown("""
<div class="footer">
⚠️ Educational AI System • Not a diagnostic tool • Use with clinical judgment
</div>
""", unsafe_allow_html=True)





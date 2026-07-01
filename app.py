"""
Spam Email/SMS Classifier - Professional Dark UI
Run with: streamlit run app.py
"""

import streamlit as st
import pickle

# Page config
st.set_page_config(page_title="Spam Detector | AI Project", page_icon="🛡️", layout="centered")

# ---------- Custom CSS ----------
st.markdown("""
<style>
    /* Overall font */
    html, body, [class*="css"] {
        font-family: 'Segoe UI', sans-serif;
    }

    /* Main title */
    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00D9FF, #7B61FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0px;
    }
    .subtitle {
        text-align: center;
        color: #9CA3AF;
        font-size: 0.95rem;
        margin-top: 4px;
        margin-bottom: 25px;
    }

    /* Card container */
    .card {
        background-color: #1A1D24;
        padding: 20px 25px;
        border-radius: 14px;
        border: 1px solid #2A2E37;
        margin-bottom: 20px;
    }

    /* Metric badges */
    .badge-row {
        display: flex;
        gap: 12px;
        justify-content: center;
        margin-bottom: 20px;
    }
    .badge {
        background-color: #1A1D24;
        border: 1px solid #2A2E37;
        border-radius: 10px;
        padding: 10px 16px;
        text-align: center;
        flex: 1;
    }
    .badge-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #00D9FF;
    }
    .badge-label {
        font-size: 0.75rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #00D9FF, #7B61FF);
        color: #0E1117;
        border: none;
        border-radius: 10px;
        padding: 10px 28px;
        font-weight: 700;
        font-size: 15px;
        width: 100%;
        transition: 0.2s;
    }
    .stButton>button:hover {
        opacity: 0.85;
        transform: scale(1.01);
    }

    /* Text area */
    .stTextArea textarea {
        background-color: #1A1D24;
        border: 1px solid #2A2E37;
        border-radius: 10px;
        color: #FAFAFA;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #6B7280;
        font-size: 0.8rem;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Load model ----------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model()

# ---------- Header ----------
st.markdown('<div class="main-title">🛡️ Spam Detector AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">NLP-based Spam Classification System · TF-IDF + Naive Bayes</div>', unsafe_allow_html=True)

# ---------- Stats badges ----------
st.markdown("""
<div class="badge-row">
    <div class="badge">
        <div class="badge-value">97.76%</div>
        <div class="badge-label">Accuracy</div>
    </div>
    <div class="badge">
        <div class="badge-value">5,572</div>
        <div class="badge-label">Training Samples</div>
    </div>
    <div class="badge">
        <div class="badge-value">3000</div>
        <div class="badge-label">TF-IDF Features</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------- Input Card ----------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("##### 📨 Enter Message to Analyze")
user_input = st.text_area(
    "message_input",
    height=140,
    placeholder="e.g. Congratulations! You've won a free iPhone. Click here to claim...",
    label_visibility="collapsed"
)
check_btn = st.button("🔍 Analyze Message")
st.markdown('</div>', unsafe_allow_html=True)

# ---------- Result ----------
if check_btn:
    if user_input.strip() == "":
        st.warning("⚠️ Pehle koi message likho ya paste karo.")
    else:
        vec = vectorizer.transform([user_input])
        prediction = model.predict(vec)[0]
        probability = model.predict_proba(vec)[0]

        if prediction == 1:
            st.markdown(f"""
            <div class="card" style="border-left: 4px solid #FF4B4B;">
                <h4 style="color:#FF4B4B; margin:0;">🚨 SPAM DETECTED</h4>
                <p style="color:#9CA3AF; margin-top:8px;">Confidence: <b style="color:#FAFAFA;">{probability[1]*100:.2f}%</b></p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="card" style="border-left: 4px solid #00D9FF;">
                <h4 style="color:#00D9FF; margin:0;">✅ NOT SPAM (Safe)</h4>
                <p style="color:#9CA3AF; margin-top:8px;">Confidence: <b style="color:#FAFAFA;">{probability[0]*100:.2f}%</b></p>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("📊 View Probability Breakdown"):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Ham Probability", f"{probability[0]*100:.2f}%")
            with col2:
                st.metric("Spam Probability", f"{probability[1]*100:.2f}%")

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### ℹ️ About This Project")
    st.write("Built as part of an **AI/ML Internship** project using classical NLP techniques.")

    st.markdown("---")
    st.markdown("### 🧠 Model Details")
    st.write("**Algorithm:** Multinomial Naive Bayes")
    st.write("**Vectorization:** TF-IDF")
    st.write("**Dataset:** SMS Spam Collection")

    st.markdown("---")
    st.markdown("### 🧪 Try Sample Messages")
    st.code("WINNER!! You have won a $1000 cash prize. Call now!", language=None)
    st.code("Hey, are we still meeting for lunch tomorrow?", language=None)

# ---------- Footer ----------
st.markdown('<div class="footer">Made with Streamlit · scikit-learn · Python</div>', unsafe_allow_html=True)

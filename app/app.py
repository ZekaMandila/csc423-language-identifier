"""
CSC423 NLP Term Project – Deployment
Language Identification System (Streamlit App)
Run with: streamlit run app.py
"""

import streamlit as st
import joblib
import re
import string
import os

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Kenyan Language Identifier",
    page_icon="🌍",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── CSS Styling ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        text-align: center;
        background: linear-gradient(135deg, #006600 0%, #cc0000 50%, #000000 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        text-align: center;
        color: #555;
        margin-bottom: 2rem;
        font-size: 1rem;
    }
    .result-box {
        background: linear-gradient(135deg, #f0fff4, #e6f7ff);
        border-left: 5px solid #006600;
        border-radius: 10px;
        padding: 1.5rem 2rem;
        margin-top: 1.5rem;
        font-size: 1.3rem;
        font-weight: bold;
    }
    .lang-badge {
        display: inline-block;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-size: 1.6rem;
        font-weight: 800;
        margin-top: 0.5rem;
    }
    .stTextArea textarea {
        font-size: 1.1rem;
        border-radius: 8px;
    }
    .sample-btn {
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Preprocessing (same as training) ─────────────────────────
def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    sheng_normalizer = {
        'maze': 'manze', 'buda': 'buddy', 'poa': 'cool',
        'tao': 'nairobi', 'base': 'home', 'msee': 'person',
        'fala': 'foolish', 'chapaa': 'money', 'dame': 'girl',
        'wasee': 'people', 'float': 'lend', 'kakitu': 'thing',
        'kanjo': 'nairobi city council',
    }
    tokens = text.split()
    tokens = [sheng_normalizer.get(t, t) for t in tokens]
    return ' '.join(tokens).strip()

# ── Load Model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'best_model.pkl')
    labels_path = os.path.join(os.path.dirname(__file__), 'models', 'labels.pkl')
    if not os.path.exists(model_path):
        return None, None
    pipeline = joblib.load(model_path)
    labels = joblib.load(labels_path)
    return pipeline, labels

pipeline, labels = load_model()

# ── Language Metadata ─────────────────────────────────────────
LANG_INFO = {
    'English':  {'flag': '🇬🇧', 'color': '#1565C0', 'desc': 'English – widely used in Kenya for education, business & government.'},
    'Swahili':  {'flag': '🇰🇪', 'color': '#2E7D32', 'desc': 'Kiswahili – Kenya\'s national and official language spoken nationwide.'},
    'Sheng':    {'flag': '🌆', 'color': '#E65100',  'desc': 'Sheng – urban Kenyan slang mixing Swahili, English, and local languages.'},
    'Luhya':    {'flag': '🌿', 'color': '#6A1B9A',  'desc': 'Luhya – a Bantu language spoken by the Luhya community of western Kenya.'},
}

SAMPLE_TEXTS = {
    'English':  'The weather is very nice this morning',
    'Swahili':  'Ninakwenda sokoni kununua mboga leo',
    'Sheng':    'Maze buda hiyo gari ni ya moto kabisa',
    'Luhya':    'Omwana oyo ali mukhono sana kweli',
}

# ── UI ────────────────────────────────────────────────────────
st.markdown('<h1 class="main-header">🌍 Kenyan Language Identifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">CSC423 NLP Project — Detects English, Swahili, Sheng & Luhya</p>', unsafe_allow_html=True)

# Sample text buttons
st.markdown("**Try a sample:**")
cols = st.columns(4)
for i, (lang, sample) in enumerate(SAMPLE_TEXTS.items()):
    info = LANG_INFO[lang]
    if cols[i].button(f"{info['flag']} {lang}", key=f"sample_{lang}"):
        st.session_state['input_text'] = sample

# Text input
user_input = st.text_area(
    "Enter text to identify language:",
    value=st.session_state.get('input_text', ''),
    height=120,
    placeholder="Type or paste any text in English, Swahili, Sheng, or Luhya...",
    key="text_input"
)

# Identify button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    identify_clicked = st.button("🔍 Identify Language", use_container_width=True, type="primary")

# Prediction
if identify_clicked:
    if not user_input.strip():
        st.warning("⚠️ Please enter some text first.")
    elif pipeline is None:
        st.error("❌ Model not found. Please run `train_models.py` first.")
    else:
        processed = preprocess_text(user_input.strip())
        prediction = pipeline.predict([processed])[0]
        info = LANG_INFO.get(prediction, {'flag': '❓', 'color': '#333', 'desc': ''})

        # Try to get confidence (not available for LinearSVC without calibration)
        try:
            proba = pipeline.predict_proba([processed])[0]
            confidence = max(proba) * 100
            conf_text = f"Confidence: **{confidence:.1f}%**"
        except AttributeError:
            conf_text = ""

        st.markdown(f"""
        <div class="result-box">
            <div style="color:#333; margin-bottom:0.3rem; font-size:1rem; font-weight:400;">Detected Language</div>
            <span class="lang-badge" style="background-color:{info['color']}22; color:{info['color']}; border: 2px solid {info['color']};">
                {info['flag']} {prediction}
            </span>
            <div style="color:#555; font-size:0.95rem; font-weight:400; margin-top:0.8rem;">{info['desc']}</div>
        </div>
        """, unsafe_allow_html=True)

        if conf_text:
            st.markdown(conf_text)

# ── Sidebar Info ──────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About This App")
    st.markdown("""
**CSC423 — Special Topics in NLP**
**Term Project**

This system automatically detects the language of short text input across:

| Language | Description |
|----------|-------------|
| 🇬🇧 English | Official language |
| 🇰🇪 Swahili | National language |
| 🌆 Sheng | Urban slang |
| 🌿 Luhya | Western Kenya |

**Model:** Naïve Bayes with Character N-grams (TF-IDF)

**Accuracy:** 92%

---
*Built with Python, Scikit-learn & Streamlit*
    """)

st.markdown("---")
st.markdown(
    "<center><small>CSC423 NLP Project · Language Identification System · Kenya 🇰🇪</small></center>",
    unsafe_allow_html=True
)

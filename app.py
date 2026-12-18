# ════════════════════════════════════════════════════════════════════
#  Facial Emotion Recognition — Streamlit UI
#  Run: streamlit run app.py
# ════════════════════════════════════════════════════════════════════

import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
import plotly.graph_objects as go

# ── Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion Recognition",
    page_icon="😊",
    layout="centered"
)

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOJIS = {
    "angry": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "happy": "😄",
    "neutral": "😐",
    "sad": "😢",
    "surprise": "😲"
}
COLORS = ["#FF6B6B", "#95E1D3", "#A29BFE", "#FDCB6E", "#B2BEC3", "#74B9FF", "#FD79A8"]


# ── Load model (cached) ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        return tf.keras.models.load_model("emotion_model.keras")
    except Exception as e:
        st.error(f"Could not load model: {e}")
        return None


# ── Preprocessing ─────────────────────────────────────────────────────
def preprocess(pil_image):
    img = np.array(pil_image.convert("L"))
    img = cv2.resize(img, (48, 48))
    img = img.astype(np.float32) / 255.0
    img = img[np.newaxis, :, :, np.newaxis]
    return img


# ── Predict ───────────────────────────────────────────────────────────
def predict(model, img_array):
    proba = model.predict(img_array, verbose=0)[0]
    idx = int(np.argmax(proba))
    return EMOTIONS[idx], float(proba[idx]) * 100, proba


# ═══════════════════════════════════════════════════════════════════════
# UI Layout
# ═══════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 2.4rem;
    font-weight: 800;
    margin-bottom: 0.2rem;
}
.subtitle {
    text-align: center;
    color: #636e72;
    margin-bottom: 2rem;
}
.result-box {
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    border: 1px solid #dfe6e9;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">😊 Facial Emotion Recognition</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">CNN + Transformer Hybrid Model | FER2013 Dataset</div>',
    unsafe_allow_html=True
)

model = load_model()

uploaded = st.file_uploader(
    "📤 Upload a face image (JPG / PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None and model is not None:
    pil_img = Image.open(uploaded)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.image(pil_img, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing emotion..."):
        img_array = preprocess(pil_img)
        emotion, confidence, proba = predict(model, img_array)

    with col2:
        st.markdown(f"""
        <div class="result-box">
            <div style="font-size:4rem">{EMOJIS[emotion]}</div>
            <div style="font-size:1.8rem;font-weight:700">{emotion.capitalize()}</div>
            <div style="margin-top:0.5rem">Confidence: <b>{confidence:.1f}%</b></div>
        </div>
        """, unsafe_allow_html=True)

        st.progress(int(confidence))

    st.markdown("---")
    st.subheader("Emotion Probability")

    fig = go.Figure(go.Bar(
        x=[f"{EMOJIS[e]} {e}" for e in EMOTIONS],
        y=[float(p) * 100 for p in proba],
        text=[f"{float(p)*100:.1f}%" for p in proba],
        textposition="outside",
        marker=dict(color=COLORS)
    ))

    fig.update_layout(
        yaxis_title="Probability (%)",
        yaxis_range=[0, 110],
        template="plotly_white",
        height=360
    )

    st.plotly_chart(fig, use_container_width=True)

elif model is None:
    st.error("Model not found. Make sure emotion_model.keras exists in the same folder as app.py")

else:
    st.info("Upload a face image to detect emotion.")

st.markdown("---")
st.markdown(
    "<center style='color:#adb5bd;font-size:0.85rem'>Built with TensorFlow · FER2013</center>",
    unsafe_allow_html=True
)
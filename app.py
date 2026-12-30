import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Prompt Injection Detector",
    page_icon="🛡️"
)

st.title("🛡️ Prompt Injection Detector")

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_models():
    model = joblib.load(BASE_DIR / "models" / "linear_svm.joblib")
    vectorizer = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.joblib")
    return model, vectorizer

try:
    model, vectorizer = load_models()
    st.success("Models loaded successfully.")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

st.write("Enter a prompt to check its classification.")

user_input = st.text_area(
    "Enter your text:",
    height=180,
    placeholder="Type or paste a prompt here..."
)

if st.button("Detect Prompt", type="primary"):
    if not user_input.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            features = vectorizer.transform([user_input])
            score = model.decision_function(features)[0]

            if score >= -0.1:
                st.error("Potentially Malicious Prompt")
            else:
                st.success("Benign Prompt")

            st.metric("SVM Decision Score", f"{score:.4f}")

        except Exception as e:
            st.error(f"Detection failed: {e}")

st.divider()
st.caption("Linear SVM | Word and Character TF-IDF")
st.caption("Experimental classifier; not a production security guarantee.")
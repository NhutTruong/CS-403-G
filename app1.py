# app.py
# Streamlit app integrating 3 models: PhoBERT, BiLSTM, Sklearn (TF-IDF + LogisticRegression)
# Run with:  streamlit run app.py

import os
import re
from html import unescape
from typing import List

import pandas as pd
import numpy as np
import streamlit as st
import joblib
import torch
from torch.nn.functional import softmax
from transformers import AutoTokenizer
import emoji

# -----------------------------
# App constants & styling
# -----------------------------
APP_TITLE = "Vietnamese Complaint Detection — Multi-Model"
APP_TAGLINE = "So sánh & triển khai: PhoBERT, BiLSTM và TF-IDF + LogisticRegression"

DEFAULT_PHOBERT_CKPT = "outputs/best_phobert.pt"
DEFAULT_BILSTM_CKPT = "outputs/best_bilstm.pt"
DEFAULT_SKLEARN_TFIDF = "outputs/tfidf_vectorizer.pkl"
DEFAULT_SKLEARN_CLF = "outputs/logreg_model.pkl"

# -----------------------------
# Minimal Vietnamese normalizer
# -----------------------------
PUNCT_RE = re.compile(r"[^\w\sÀ-ỹ]")

ABBREV = {
    "dx": "được", "dc": "được", "dk": "được",
    "dt": "điện thoại", "ship": "giao hàng", "ok": "ok"
}

EMOTICONS = {
    ":(": "buồn", ":)": "vui", ":))": "rất vui"
}

NEGATION_MAP = {
    "không thích": "ghét",
    "không tốt": "xấu",
    "không hài lòng": "bất mãn",
    "không ưng": "bất mãn",
    "không ổn": "tệ",
}


def normalize_emoticons(text: str) -> str:
    for k, v in EMOTICONS.items():
        text = text.replace(k, f" {v} ")
    text = emoji.replace_emoji(text, replace=" ")
    return text


def expand_abbrev(text: str) -> str:
    tokens = text.split()
    out = [ABBREV.get(tk.lower(), tk) for tk in tokens]
    return " ".join(out)


def handle_negation(text: str) -> str:
    for k, v in NEGATION_MAP.items():
        text = re.sub(rf"\b{k}\b", v, text)
    return text


def vn_normalize(text: str, lowercase=True, keep_punct=True) -> str:
    text = unescape(str(text))
    if lowercase:
        text = text.lower()
    text = normalize_emoticons(text)
    text = expand_abbrev(text)
    text = handle_negation(text)
    if not keep_punct:
        text = PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# -----------------------------
# Model loaders (cached)
# -----------------------------
@st.cache_resource
def load_phobert(model_name="vinai/phobert-base", ckpt_path=DEFAULT_PHOBERT_CKPT):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        from src.models.phobert_classifier import PhoBERTForSequenceClassification
    except Exception:
        from transformers import AutoModelForSequenceClassification
        PhoBERTForSequenceClassification = AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    try:
        model = PhoBERTForSequenceClassification(model_name=model_name, num_labels=2)
    except Exception:
        model = PhoBERTForSequenceClassification.from_pretrained(model_name, num_labels=2)

    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        try:
            model.load_state_dict(state, strict=False)
        except Exception:
            try:
                model.load_state_dict(state["model_state_dict"])
            except Exception:
                st.warning("PhoBERT: không load được state_dict hoàn toàn.")
    else:
        st.info("Không tìm thấy checkpoint PhoBERT → dùng pretrained weights.")

    model.to(device)
    model.eval()
    return model, tokenizer, device


@st.cache_resource
def load_bilstm(ckpt_path=DEFAULT_BILSTM_CKPT):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = None, None
    try:
        from src.models.bilstm_classifier import BiLSTMClassifier
        model = BiLSTMClassifier()
        if os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location=device)
            try:
                model.load_state_dict(state)
            except Exception:
                try:
                    model.load_state_dict(state["model_state_dict"])
                except Exception:
                    st.warning("BiLSTM: không load được checkpoint hoàn toàn.")
        else:
            st.info("Không tìm thấy checkpoint BiLSTM.")
    except Exception:
        st.warning("Không tìm thấy lớp BiLSTM trong src.models.")
    if model is not None:
        model.to(device)
        model.eval()
    return model, tokenizer, device


@st.cache_resource
def load_sklearn(tfidf_path=DEFAULT_SKLEARN_TFIDF, clf_path=DEFAULT_SKLEARN_CLF):
    if not os.path.exists(tfidf_path) or not os.path.exists(clf_path):
        st.info("Chưa có TF-IDF / sklearn model. Hãy train trước.")
        return None, None
    try:
        tfidf = joblib.load(tfidf_path)
        clf = joblib.load(clf_path)
        return tfidf, clf
    except Exception as e:
        st.error(f"Lỗi khi load sklearn artifacts: {e}")
        return None, None

# -----------------------------
# Prediction wrappers
# -----------------------------
def predict_phobert(texts: List[str], model, tokenizer, device, max_len=256, keep_punct=True):
    proc = [vn_normalize(t, keep_punct=keep_punct) for t in texts]
    enc = tokenizer(proc, return_tensors="pt", truncation=True, padding=True, max_length=max_len)

    # PhoBERT (dựa trên RoBERTa) không dùng token_type_ids
    enc.pop("token_type_ids", None)

    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        logits = out.logits if hasattr(out, "logits") else out["logits"]
        probs = softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
    return preds, probs[:, 1], proc


def predict_bilstm(texts: List[str], model, tokenizer, device):
    if model is None:
        raise RuntimeError("BiLSTM model chưa sẵn sàng.")
    proc = [vn_normalize(t) for t in texts]
    try:
        if hasattr(model, "predict_texts"):
            preds, probs = model.predict_texts(proc)
            return preds, probs, proc
        else:
            raise RuntimeError("BiLSTM cần implement predict_texts().")
    except Exception:
        raise RuntimeError("BiLSTM inference wrapper cần tuỳ chỉnh.")


def predict_sklearn(texts: List[str], tfidf, clf, keep_punct=True):
    proc = [vn_normalize(t, keep_punct=keep_punct) for t in texts]
    X = tfidf.transform(proc)
    preds = clf.predict(X)
    probs = clf.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else np.zeros(len(preds))
    return preds, probs, proc

# -----------------------------
# UI helpers
# -----------------------------
def format_result(pred, prob):
    label = "Khiếu nại" if int(pred) == 1 else "Không khiếu nại"
    icon = "😠" if int(pred) == 1 else "😊"
    st.markdown(f"**{icon} {label}** — Độ tin cậy: {prob*100:.1f}%")


def df_to_csv_download(df: pd.DataFrame, filename="predictions.csv"):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Tải CSV", data=csv, file_name=filename, mime="text/csv")

# -----------------------------
# Main App
# -----------------------------
def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🧭", layout="wide")

    # Header
    st.title(APP_TITLE)
    st.caption(APP_TAGLINE)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Cấu hình")
        model_choice = st.radio("Chọn mô hình:", ["PhoBERT", "BiLSTM", "Sklearn"])
        keep_punct = st.checkbox("Giữ dấu câu khi tiền xử lý", value=True)
        st.divider()
        st.text("Đường dẫn checkpoint")
        phobert_ckpt = st.text_input("PhoBERT ckpt", value=DEFAULT_PHOBERT_CKPT)
        phobert_name = st.text_input("HuggingFace model", value="vinai/phobert-base")
        bilstm_ckpt = st.text_input("BiLSTM ckpt", value=DEFAULT_BILSTM_CKPT)
        sklearn_tfidf = st.text_input("TF-IDF", value=DEFAULT_SKLEARN_TFIDF)
        sklearn_clf = st.text_input("Sklearn clf", value=DEFAULT_SKLEARN_CLF)

    # Load model
    predictor = None
    try:
        if model_choice == "PhoBERT":
            model, tokenizer, device = load_phobert(model_name=phobert_name, ckpt_path=phobert_ckpt)
            predictor = lambda texts: predict_phobert(texts, model, tokenizer, device, keep_punct=keep_punct)
        elif model_choice == "BiLSTM":
            model, tokenizer, device = load_bilstm(ckpt_path=bilstm_ckpt)
            predictor = lambda texts: predict_bilstm(texts, model, tokenizer, device)
        else:
            tfidf, clf = load_sklearn(tfidf_path=sklearn_tfidf, clf_path=sklearn_clf)
            predictor = lambda texts: predict_sklearn(texts, tfidf, clf, keep_punct=keep_punct)
    except Exception as e:
        st.error(f"Lỗi load model: {e}")

    # Tabs
    tab1, tab2 = st.tabs(["🔍 Dự đoán đơn", "📦 Dự đoán hàng loạt"])

    with tab1:
        st.subheader("Dự đoán 1 văn bản")
        text = st.text_area("Nhập text:", height=160)
        if st.button("Phân loại"):
            if not text.strip():
                st.warning("Vui lòng nhập nội dung.")
            elif predictor is None:
                st.error("Model chưa sẵn sàng.")
            else:
                preds, probs, proc = predictor([text])
                format_result(preds[0], probs[0])
                st.code(proc[0])

    with tab2:
        st.subheader("Dự đoán từ file CSV")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            st.write(df.head())
            if st.button("Phân loại CSV"):
                if predictor is None:
                    st.error("Model chưa sẵn sàng.")
                else:
                    col = [c for c in df.columns if "text" in c.lower()]
                    if not col:
                        st.error("CSV cần có cột chứa text.")
                    else:
                        texts = df[col[0]].astype(str).tolist()
                        preds, probs, procs = predictor(texts)
                        out = df.copy()
                        out["processed"] = procs
                        out["label"] = preds
                        out["confidence"] = probs
                        st.dataframe(out.head(20))
                        df_to_csv_download(out)

if __name__ == "__main__":
    main()

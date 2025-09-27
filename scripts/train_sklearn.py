# scripts/train_sklearn.py
import argparse, yaml, pandas as pd
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import os

def load_cfg(path):
    with open(path,"r",encoding="utf-8") as f: 
        return yaml.safe_load(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    data_dir = cfg["data"]["save_dir"]

    # đọc file csv với sep=";"
    tr = pd.read_csv(f"{data_dir}/train.csv", sep=";", encoding="utf-8")
    va = pd.read_csv(f"{data_dir}/val.csv", sep=";", encoding="utf-8")
    te = pd.read_csv(f"{data_dir}/test.csv", sep=";", encoding="utf-8")

    print("Train columns:", tr.columns.tolist())

    # chuẩn bị dữ liệu
    X_train = pd.concat([tr[cfg["data"]["text_col"]].astype(str), 
                         va[cfg["data"]["text_col"]].astype(str)])
    y_train = pd.concat([tr[cfg["data"]["label_col"]].astype(int), 
                         va[cfg["data"]["label_col"]].astype(int)])
    X_test  = te[cfg["data"]["text_col"]].astype(str)
    y_test  = te[cfg["data"]["label_col"]].astype(int)

    # vectorizer
    tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=100000)
    Xtr = tfidf.fit_transform(X_train)
    Xt  = tfidf.transform(X_test)

    # train model
    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xtr, y_train)
    y_pred = clf.predict(Xt)

    # đánh giá
    print(classification_report(y_test, y_pred, digits=4))
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Macro F1:", f1_score(y_test, y_pred, average="macro"))
    print("Macro Precision:", precision_score(y_test, y_pred, average="macro"))
    print("Macro Recall:", recall_score(y_test, y_pred, average="macro"))

    # === SAVE MODEL & VECTORIZER ===
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(tfidf, "outputs/tfidf_vectorizer.pkl")
    joblib.dump(clf, "outputs/logreg_model.pkl")
    print("✅ Saved model & vectorizer into outputs/")

if __name__ == "__main__":
    main()

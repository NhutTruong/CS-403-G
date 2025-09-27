import argparse, os, pandas as pd, yaml
from sklearn.model_selection import train_test_split
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocessing.normalizer import VietnameseNormalizer
from src.preprocessing.tokenizer import VietnameseTokenizer
from src.utils.io import ensure_dir

def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def maybe_inherit(cfg):
    if "inherits" in cfg:
        base = load_cfg(f"configs/{cfg['inherits']}.yaml" if not cfg['inherits'].endswith(".yaml") else cfg['inherits'])
        del cfg["inherits"]
        base.update(cfg)
        return base
    return cfg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()

    cfg = maybe_inherit(load_cfg(args.config))
    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]

    df = pd.read_csv(data_cfg["input_path"])
    if "text_tokenized" in df.columns:
        print("🔹 Dùng cột 'text_tokenized'")
        text_series = df["text_tokenized"].astype(str)
        do_tokenize = False
    elif "text_raw" in df.columns:
        print("🔹 Dùng cột 'text_raw'")
        text_series = df["text_raw"].astype(str)
        do
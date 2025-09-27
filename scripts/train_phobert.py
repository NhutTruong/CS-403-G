import argparse, os, yaml, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.datasets import TextDataset
from src.models.phobert_classifier import PhoBERTForSequenceClassification
from src.utils.metrics import macro_scores
from src.utils.io import ensure_dir

def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def maybe_inherit(cfg):
    if "inherits" in cfg:
        base_path = cfg["inherits"]
        if not os.path.isabs(base_path) and not os.path.dirname(base_path):
            base_path = os.path.join("configs", base_path)
        with open(base_path, "r", encoding="utf-8") as f:
            base = yaml.safe_load(f)
        merged = {**base, **{k: v for k, v in cfg.items() if k != "inherits"}}
        return merged
    return cfg

def evaluate(model, loader, device):
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].numpy().tolist()
            batch = {k: v.to(device) for k, v in batch.items()}
            if "token_type_ids" in batch:
                del batch["token_type_ids"]
            logits = model(**batch)["logits"]
            pred = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
            preds += pred
            gts += labels
    return macro_scores(gts, preds)

def log_to_file(path, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phobert.yaml")
    args = ap.parse_args()

    cfg = maybe_inherit(load_cfg(args.config))
    data_dir = cfg["data"]["save_dir"]
    out_dir = cfg["logging"]["output_dir"]
    ensure_dir(out_dir)
    log_path = os.path.join(out_dir, "training_log.txt")

    model_name = cfg["model"]["name"]
    bs = int(cfg["training"]["batch_size"])
    max_epochs = int(cfg["training"]["max_epochs"])
    lr = float(cfg["training"]["lr"])
    wd = float(cfg["training"].get("weight_decay", 0.01))
    patience = int(cfg["training"].get("early_stop_patience", 3))
    text_col = cfg["data"].get("text_col", "review_tokenize")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    train_ds = TextDataset(os.path.join(data_dir, "train.csv"), text_col=text_col, tokenizer=tokenizer, max_len=256)
    val_ds   = TextDataset(os.path.join(data_dir, "val.csv"), text_col=text_col, tokenizer=tokenizer, max_len=256)
    test_ds  = TextDataset(os.path.join(data_dir, "test.csv"), text_col=text_col, tokenizer=tokenizer, max_len=256)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=bs)
    test_loader  = DataLoader(test_ds, batch_size=bs)

    print("[DEBUG] Tổng số mẫu huấn luyện:", len(train_ds))
    print("[DEBUG] Số batch huấn luyện:", len(train_loader))
    for batch in train_loader:
        print("[DEBUG] Batch đầu tiên:", {k: v.shape for k, v in batch.items()})
        break

    model = PhoBERTForSequenceClassification(
        model_name=model_name,
        num_labels=2,
        dropout=cfg["model"].get("dropout", 0.1),
        freeze_backbone=cfg["model"].get("freeze_backbone", False),
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps = len(train_loader) * max_epochs
    sched = get_linear_schedule_with_warmup(
        optim,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    best_f1 = -1
    wait = 0
    ckpt_path = os.path.join(out_dir, "best_phobert.pt")

    log_to_file(log_path, f"=== Training PhoBERT ===")
    log_to_file(log_path, f"Model: {model_name}")
    log_to_file(log_path, f"Batch size: {bs}, Max epochs: {max_epochs}, LR: {lr}, Weight decay: {wd}")
    log_to_file(log_path, f"Checkpoint path: {ckpt_path}\n")

    for epoch in range(1, max_epochs + 1):
        print(f"[DEBUG] Bắt đầu epoch {epoch}")
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs}"):
            try:
                batch = {k: v.to(device) for k, v in batch.items()}
                if "token_type_ids" in batch:
                    del batch["token_type_ids"]
                out = model(**batch)
                loss = out["loss"]
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                total_loss += loss.item()
            except Exception as e:
                print(f"[ERROR] Lỗi trong batch: {e}")
                break

        val_scores = evaluate(model, val_loader, device)
        val_log = (f"[VAL] epoch={epoch} loss={total_loss/len(train_loader):.4f} "
                   f"acc={val_scores['accuracy']:.4f} f1={val_scores['macro_f1']:.4f} "
                   f"prec={val_scores['macro_precision']:.4f} rec={val_scores['macro_recall']:.4f}")
        print(val_log)
        log_to_file(log_path, val_log)

        if val_scores["macro_f1"] > best_f1:
            best_f1 = val_scores["macro_f1"]
            wait = 0
            torch.save(model.state_dict(), ckpt_path)
            print(f"✔ Saved best checkpoint to {ckpt_path}")
            log_to_file(log_path, f"✔ Saved best checkpoint to {ckpt_path}")
        else:
            wait += 1
            if wait >= patience:
                print("⏹ Early stopping.")
                log_to_file(log_path, "⏹ Early stopping.")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_scores = evaluate(model, test_loader, device)
    test_log = (f"[TEST] acc={test_scores['accuracy']:.4f} f1={test_scores['macro_f1']:.4f} "
                f"prec={test_scores['macro_precision']:.4f} rec={test_scores['macro_recall']:.4f}")
    print(test_log)
    log_to_file(log_path, test_log)

if __name__ == "__main__":
    main()

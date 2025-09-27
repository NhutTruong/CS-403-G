# scripts/train_bilstm.py

import argparse
import os
import yaml
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.datasets import TextDataset
from src.models.bilstm import BiLSTMWithAttention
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
        with open(base_path, "r", encoding="utf-8") as bf:
            base = yaml.safe_load(bf)
        merged = {**base, **{k: v for k, v in cfg.items() if k != "inherits"}}
        return merged
    return cfg

def evaluate(model, loader, device):
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].cpu().numpy().tolist()
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask", None)
            )
            logits = out["logits"]
            pred = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
            preds += pred
            gts += labels
    return macro_scores(gts, preds)

def log_to_file(path, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bilstm.yaml")
    args = ap.parse_args()

    cfg = maybe_inherit(load_cfg(args.config))
    data_dir = cfg["data"]["save_dir"]
    out_dir  = cfg["logging"]["output_dir"]
    ensure_dir(out_dir)
    log_path = os.path.join(out_dir, "training_log.txt")

    # Hyperparameters
    model_name = cfg["model"]["name"]
    hidden_dim = cfg["model"]["hidden_dim"]
    num_layers = cfg["model"]["num_layers"]
    dropout    = cfg["model"]["dropout"]
    freeze_emb = cfg["model"].get("freeze_emb", False)
    num_labels = cfg["model"].get("num_labels", 2)

    bs         = int(cfg["training"]["batch_size"])
    max_epochs = int(cfg["training"]["max_epochs"])
    lr         = float(cfg["training"]["lr"])
    wd         = float(cfg["training"].get("weight_decay", 0.0))
    patience   = int(cfg["training"].get("early_stop_patience", 3))
    warmup_ratio = float(cfg["training"].get("warmup_ratio", 0.0))

    text_col   = cfg["data"]["text_col"]
    max_len    = cfg["model"].get("max_length", 256)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    # Prepare datasets and loaders
    train_ds = TextDataset(
        os.path.join(data_dir, "train.csv"),
        text_col=text_col,
        tokenizer=tokenizer,
        max_len=max_len
    )
    val_ds = TextDataset(
        os.path.join(data_dir, "val.csv"),
        text_col=text_col,
        tokenizer=tokenizer,
        max_len=max_len
    )
    test_ds = TextDataset(
        os.path.join(data_dir, "test.csv"),
        text_col=text_col,
        tokenizer=tokenizer,
        max_len=max_len
    )

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=bs)
    test_loader  = DataLoader(test_ds, batch_size=bs)

    print("[DEBUG] Tổng số mẫu huấn luyện:", len(train_ds))
    print("[DEBUG] Số batch huấn luyện:", len(train_loader))
    for batch in train_loader:
        print("[DEBUG] Batch đầu tiên:", {k: v.shape for k, v in batch.items()})
        break

    # Model, optimizer, scheduler
    model = BiLSTMWithAttention(
        model_name=model_name,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        num_labels=num_labels,
        freeze_emb=freeze_emb
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps = len(train_loader) * max_epochs
    num_warmup_steps = int(warmup_ratio * total_steps)
    sched = get_linear_schedule_with_warmup(
        optim,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=total_steps
    )

    best_f1 = -1.0
    wait = 0
    ckpt_path = os.path.join(out_dir, "best_bilstm.pt")

    # Write header to log
    log_to_file(log_path, "=== Training BiLSTMWithAttention ===")
    log_to_file(log_path, f"Model: {model_name}, hidden_dim={hidden_dim}, num_layers={num_layers}, dropout={dropout}")
    log_to_file(log_path, f"Batch size: {bs}, Max epochs: {max_epochs}, LR: {lr}, Weight decay: {wd}, Warmup ratio: {warmup_ratio}")
    log_to_file(log_path, f"Checkpoint path: {ckpt_path}\n")

    # Training loop
    for epoch in range(1, max_epochs + 1):
        print(f"[DEBUG] Bắt đầu epoch {epoch}")
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask", None),
                labels=batch["labels"]
            )
            loss = out["loss"]

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()

            total_loss += loss.item()

        # Validation
        val_scores = evaluate(model, val_loader, device)
        avg_loss = total_loss / len(train_loader)
        val_log = (
            f"[VAL] epoch={epoch} loss={avg_loss:.4f} "
            f"acc={val_scores['accuracy']:.4f} f1={val_scores['macro_f1']:.4f} "
            f"prec={val_scores['macro_precision']:.4f} rec={val_scores['macro_recall']:.4f}"
        )
        print(val_log)
        log_to_file(log_path, val_log)

        # Checkpoint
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

    # Load best model and test
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_scores = evaluate(model, test_loader, device)
    test_log = (
        f"[TEST] acc={test_scores['accuracy']:.4f} "
        f"f1={test_scores['macro_f1']:.4f} "
        f"prec={test_scores['macro_precision']:.4f} "
        f"rec={test_scores['macro_recall']:.4f}"
    )
    print(test_log)
    log_to_file(log_path, test_log)

    # Save final model
    final_path = os.path.join(out_dir, "final_bilstm.pt")
    torch.save(model.state_dict(), final_path)
    print(f"✔ Saved final model to {final_path}")
    log_to_file(log_path, f"✔ Saved final model to {final_path}")

if __name__ == "__main__":
    main()

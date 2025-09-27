import torch
import pandas as pd
from torch.utils.data import Dataset

class TextDataset(Dataset):
    def __init__(self, csv_path, text_col="review_tokenize", label_col="label", tokenizer=None, max_len=256):
        self.df = pd.read_csv(csv_path, sep=";", encoding="utf-8")
        #print("[DEBUG] Columns in CSV:", self.df.columns.tolist())  # Kiểm tra cột
        self.text_col = text_col
        self.label_col = label_col
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row[self.text_col])
        label = int(row[self.label_col])
        if self.tokenizer:
            enc = self.tokenizer(text, padding="max_length", truncation=True,
                                 max_length=self.max_len, return_tensors="pt")
            item = {k: v.squeeze(0) for k, v in enc.items()}
            item["labels"] = torch.tensor(label, dtype=torch.long)
            return item
        return {"text": text, "labels": torch.tensor(label, dtype=torch.long)}

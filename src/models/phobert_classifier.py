import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

class PhoBERTForSequenceClassification(nn.Module):
    def __init__(self, model_name="vinai/phobert-base", num_labels=2, dropout=0.1, freeze_backbone=False):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        hidden = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        # ✅ In kích thước đầu vào để debug
        print(f"[DEBUG] input_ids: {input_ids.shape}, attention_mask: {attention_mask.shape}")

        # ✅ Gọi backbone và bắt lỗi nếu không lấy được CLS token
        try:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            pooled = out.last_hidden_state[:, 0]
        except Exception as e:
            print(f"[ERROR] Không lấy được CLS token: {e}")
            raise

        # ✅ Tính logits
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        # ✅ Kiểm tra kiểu dữ liệu của labels
        if labels is not None:
            if labels.dtype != torch.long:
                print(f"[WARNING] labels không phải torch.long, đang ép kiểu từ {labels.dtype}")
                labels = labels.long()
            loss = F.cross_entropy(logits, labels)
            return {"loss": loss, "logits": logits}

        return {"logits": logits}

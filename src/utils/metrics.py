from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

def macro_scores(gold, pred):
    return {
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, average="macro"),
        "macro_precision": precision_score(gold, pred, average="macro"),
        "macro_recall": recall_score(gold, pred, average="macro"),
    }

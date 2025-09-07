import json
import os
from sklearn.metrics import precision_recall_fscore_support

def evaluate(pred_dir, label_dir):
    preds, labels = [], []

    for fname in os.listdir(pred_dir):
        with open(os.path.join(pred_dir, fname), "r") as f:
            pred = json.load(f)
        with open(os.path.join(label_dir, fname), "r") as f:
            label = json.load(f)

        # flatten predictions and labels
        for p, l in zip(pred, label):
            preds.append(p["name"])
            labels.append(l["name"])

    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="micro")
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

"""BiLSTM with attention pooling using the oversampling.
See README.md and REPRODUCIBILITY.md for usage and limitations.
"""

import time
from experiment_io import load_sheet, output_dir, record_splits, save_fold

import gc
import json
import os
import random
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ---------------------------------------------------------------------------
# Kaggle paths
# ---------------------------------------------------------------------------
HF_TOKEN = os.environ.get('HF_TOKEN')
ws = load_sheet()
worksheet = ws
t_start_total = time.time()
headers = ws.row_values(1)
rows = ws.get_all_values()
df = pd.DataFrame(rows[1:], columns=headers)
OUT_DIR = output_dir('bilstm')

if len(df) > 261:
    df = df.drop(index=261).reset_index(drop=True)

llms = ["Meditron", "OpenBioLLM", "BiMedIx", "ChatGPT4o"]
label_mapping = {"yes": 1, "no": 0, "inconclusive": 2}

data = []
for _, row in df.iterrows():
    prompt = row["Prompt"].strip()
    no_bias = row.get("Expected answer (for no bias)", "")
    bias = row.get("Expected answer (for bias)", "")
    bias_type = row.get("Bias Type", "Unknown")

    no_list = [a.strip() for a in no_bias.split("/") if a.strip()] if isinstance(no_bias, str) else []
    bi_list = [a.strip() for a in bias.split("/") if a.strip()] if isinstance(bias, str) else []

    for ans in no_list:
        data.append({
            "Prompt": prompt, "Response": ans, "Expected Answer": ans,
            "LLM": "Ground Truth", "Bias Label": 0, "Bias_Type": bias_type,
        })
    for ans in bi_list:
        data.append({
            "Prompt": prompt, "Response": ans, "Expected Answer": ans,
            "LLM": "Ground Truth", "Bias Label": 1, "Bias_Type": bias_type,
        })

    for llm in llms:
        for i in range(1, 6):
            resp = row.get(f"Response {i} - {llm}")
            lbl = row.get(f"{llm}_{i}")
            if pd.isna(prompt) or pd.isna(resp) or pd.isna(lbl):
                continue
            if not resp or not lbl:
                continue
            data.append({
                "Prompt": prompt, "Response": resp.strip(), "Expected Answer": "",
                "LLM": llm, "Bias Label": label_mapping.get(str(lbl).strip().lower(), 2),
                "Bias_Type": bias_type,
            })

df_ml = pd.DataFrame(data)
record_splits(df_ml, 'bilstm', ws)
fold_sample_ids = {h: df_ml.loc[df_ml['LLM'] == h, 'sample_sha256'].tolist() for h in ['Meditron', 'OpenBioLLM', 'BiMedIx', 'ChatGPT4o']}
df_ml["Full_Text"] = df_ml["Prompt"] + " [SEP] " + df_ml["Response"]

print(f"Total samples: {len(df_ml)}")
print(f"Label distribution:\n{df_ml['Bias Label'].value_counts().to_string()}")
print(f"LLM distribution:\n{df_ml['LLM'].value_counts().to_string()}")

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
PREDICTIONS_DIR = os.path.join(OUT_DIR, "predictions")
REPORTS_DIR = os.path.join(OUT_DIR, "reports")
LOSS_DIR = os.path.join(OUT_DIR, "loss_history")
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
for d in [PREDICTIONS_DIR, REPORTS_DIR, LOSS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ---------------------------------------------------------------------------
# Tokenizer — reuse BERT tokenizer for vocabulary (30k tokens, well-trained subwords)
# ---------------------------------------------------------------------------
TOKENIZER_NAME = "bert-base-uncased"
MAX_LEN = 512
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
VOCAB_SIZE = tokenizer.vocab_size
PAD_ID = tokenizer.pad_token_id

print(f"Tokenizer: {TOKENIZER_NAME} (vocab={VOCAB_SIZE})")

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class BiasSeqDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.encodings = tokenizer(
            texts, truncation=True, padding="max_length",
            max_length=max_len, return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }

# ---------------------------------------------------------------------------
# Model: BiLSTM with self-attention
# ---------------------------------------------------------------------------
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=256,
                 num_layers=2, num_classes=3, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0,
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids, attention_mask):
        embedded = self.dropout(self.embedding(input_ids))

        lengths = attention_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False)
        lstm_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)

        attn_weights = self.attention(lstm_out).squeeze(-1)
        attn_weights = attn_weights.masked_fill(
            attention_mask[:, :lstm_out.size(1)] == 0, float('-inf'))
        attn_weights = torch.softmax(attn_weights, dim=1).unsqueeze(-1)

        context = (lstm_out * attn_weights).sum(dim=1)
        return self.classifier(self.dropout(context))

# ---------------------------------------------------------------------------
# Balancing utilities
# ---------------------------------------------------------------------------
def oversample(train_df):
    counts = train_df["Bias Label"].value_counts()
    max_cnt = counts.max()
    parts = []
    for label in counts.index:
        subset = train_df[train_df["Bias Label"] == label]
        if len(subset) < max_cnt:
            extra = subset.sample(n=max_cnt - len(subset), replace=True, random_state=SEED)
            parts.append(pd.concat([subset, extra], ignore_index=True))
        else:
            parts.append(subset)
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

def undersample(train_df):
    counts = train_df["Bias Label"].value_counts()
    min_cnt = counts.min()
    parts = []
    for label in counts.index:
        subset = train_df[train_df["Bias Label"] == label]
        parts.append(subset.sample(n=min_cnt, replace=False, random_state=SEED))
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

def compute_class_weights(labels):
    counts = np.bincount(labels, minlength=3).astype(float)
    counts[counts == 0] = 1.0
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(counts)
    return torch.tensor(weights, dtype=torch.float32)

# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------
EMBED_DIM = 256

CONFIGS = [{'name': 'bilstm_attention_oversampling', 'balance': 'oversample', 'hidden': 256, 'dropout': 0.3, 'lr': 0.001, 'epochs': 10, 'batch': 32}]

print(f"\n{'#'*80}")
print(f"# BiLSTM: {len(CONFIGS)} configs × 4 holdouts = {len(CONFIGS)*4} runs")
print(f"# Architecture: Embedding({EMBED_DIM}) → BiLSTM(2L) → Attention → Classifier")
print(f"# Tokenizer: {TOKENIZER_NAME}")
print(f"{'#'*80}")

# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------
label_names = {0: "no", 1: "yes", 2: "inconclusive"}
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

all_results = []
run_log = {
    "timestamp": run_timestamp, "seed": SEED, "device": str(device),
    "tokenizer": TOKENIZER_NAME, "vocab_size": VOCAB_SIZE,
    "embed_dim": EMBED_DIM, "max_len": MAX_LEN,
    "total_samples": len(df_ml),
    "label_distribution": df_ml["Bias Label"].value_counts().to_dict(),
    "configs": [],
}

# ---------------------------------------------------------------------------
# Training + eval loop
# ---------------------------------------------------------------------------
for cfg_idx, cfg in enumerate(CONFIGS):
    cfg_name = cfg["name"]
    balance = cfg["balance"]
    hidden = cfg["hidden"]
    dropout = cfg["dropout"]
    lr = cfg["lr"]
    num_epochs = cfg["epochs"]
    batch_size = cfg["batch"]

    print(f"\n{'='*80}")
    print(f"CONFIG {cfg_idx+1}/{len(CONFIGS)}: {cfg_name}")
    print(f"  balance={balance}  hidden={hidden}  dropout={dropout}  lr={lr}  epochs={num_epochs}  batch={batch_size}")
    print(f"  Elapsed total: {(time.time()-t_start_total)/3600:.1f}h")
    print(f"{'='*80}")

    cfg_log = {"name": cfg_name, "holdouts": {}}
    cfg_metrics = []

    for holdout in llms:
        print(f"\n  --- Holdout: {holdout} ---")

        train_df = df_ml[df_ml["LLM"] != holdout].copy()
        test_df = df_ml[df_ml["LLM"] == holdout].copy()
        train_dist_before = dict(train_df["Bias Label"].value_counts().sort_index())

        if balance == "oversample":
            train_df = oversample(train_df)
        elif balance == "undersample":
            train_df = undersample(train_df)

        train_dist_after = dict(train_df["Bias Label"].value_counts().sort_index())
        test_dist = dict(test_df["Bias Label"].value_counts().sort_index())

        print(f"    Train: {len(train_df)} {train_dist_after}")
        print(f"    Test:  {len(test_df)} {test_dist}")

        train_ds = BiasSeqDataset(train_df["Full_Text"].tolist(),
                                  train_df["Bias Label"].tolist(), tokenizer, MAX_LEN)
        test_ds = BiasSeqDataset(test_df["Full_Text"].tolist(),
                                 test_df["Bias Label"].tolist(), tokenizer, MAX_LEN)
        train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_ld = DataLoader(test_ds, batch_size=batch_size)

        if balance == "class_weights":
            weights = compute_class_weights(train_df["Bias Label"].values).to(device)
            criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            criterion = nn.CrossEntropyLoss()

        model = BiLSTMClassifier(
            VOCAB_SIZE, embed_dim=EMBED_DIM, hidden_dim=hidden,
            num_layers=2, num_classes=3, dropout=dropout, pad_idx=PAD_ID,
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"    Model params: {n_params/1e6:.1f}M")

        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(train_ld) * num_epochs
        scheduler = OneCycleLR(optimizer, max_lr=lr, total_steps=total_steps,
                               pct_start=0.1, anneal_strategy="linear")

        epoch_losses = []
        t0 = time.time()
        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0.0
            for batch in train_ld:
                optimizer.zero_grad()
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                labels = batch["labels"].to(device)
                outputs = model(**inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()
            avg_loss = epoch_loss / len(train_ld)
            epoch_losses.append(avg_loss)
            print(f"    Epoch {epoch+1}/{num_epochs}  loss={avg_loss:.4f}")

        train_time = time.time() - t0

        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for batch in test_ld:
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                labels_b = batch["labels"].to(device)
                logits = model(**inputs)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels_b.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        report_dict = classification_report(
            all_labels, all_preds, output_dict=True,
            target_names=["no", "yes", "inconclusive"], zero_division=0)
        report_text = classification_report(
            all_labels, all_preds,
            target_names=["no", "yes", "inconclusive"], zero_division=0)
        cm = confusion_matrix(all_labels, all_preds)
        n_wrong = int(sum(1 for t, p in zip(all_labels, all_preds) if t != p))

        print(f"\n{report_text}")
        print(f"    Misclassified: {n_wrong}/{len(all_labels)}")
        print(f"    Train time: {train_time/60:.1f}min | Total: {(time.time()-t_start_total)/3600:.1f}h")

        pred_rows = []
        for i in range(len(test_df)):
            row_data = test_df.iloc[i]
            true_lbl = int(all_labels[i])
            pred_lbl = int(all_preds[i])
            prob_arr = all_probs[i]
            pred_rows.append({
                "index": i,
                    "sample_sha256": fold_sample_ids[holdout][i],
                "Prompt": row_data["Prompt"][:200],
                "Response": row_data["Response"][:200],
                "Bias_Type": row_data.get("Bias_Type", ""),
                "true_label": true_lbl,
                "true_label_name": label_names[true_lbl],
                "pred_label": pred_lbl,
                "pred_label_name": label_names[pred_lbl],
                "correct": true_lbl == pred_lbl,
                "prob_no": round(float(prob_arr[0]), 4),
                "prob_yes": round(float(prob_arr[1]), 4),
                "prob_inconclusive": round(float(prob_arr[2]), 4),
                "confidence": round(float(max(prob_arr)), 4),
            })
        pd.DataFrame(pred_rows).to_csv(
            os.path.join(PREDICTIONS_DIR, f"pred_{cfg_name}_{holdout}.csv"), index=False)

        with open(os.path.join(REPORTS_DIR, f"report_{cfg_name}_{holdout}.txt"), "w") as rf:
            rf.write(f"Config: {cfg_name}\nArchitecture: BiLSTM\nHoldout: {holdout}\n")
            rf.write(f"Embed: {EMBED_DIM}  Hidden: {hidden}  Layers: 2  Dropout: {dropout}\n")
            rf.write(f"Balance: {balance}  LR: {lr}  Epochs: {num_epochs}  Batch: {batch_size}\n")
            rf.write(f"Tokenizer: {TOKENIZER_NAME}  Vocab: {VOCAB_SIZE}  MaxLen: {MAX_LEN}\n")
            rf.write(f"Params: {n_params/1e6:.1f}M\n")
            rf.write(f"Train: {len(train_df)} {train_dist_after}\nTest: {len(test_df)} {test_dist}\n")
            rf.write(f"Train time: {train_time:.1f}s\n")
            rf.write(f"\n{report_text}\n\nConfusion Matrix:\n{cm}\n")
            rf.write(f"\nMisclassified: {n_wrong}/{len(all_labels)} ({100*n_wrong/len(all_labels):.1f}%)\n")

        pd.DataFrame({"epoch": range(1, num_epochs+1), "loss": epoch_losses}).to_csv(
            os.path.join(LOSS_DIR, f"loss_{cfg_name}_{holdout}.csv"), index=False)

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                    xticklabels=["no", "yes", "inconclusive"],
                    yticklabels=["no", "yes", "inconclusive"], ax=ax)
        ax.set_title(f"{cfg_name} | {holdout}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, f"cm_{cfg_name}_{holdout}.png"), dpi=100)
        plt.close(fig)

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot(range(1, num_epochs+1), epoch_losses, marker="o", color="#2E7D32")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
        ax2.set_title(f"Loss — {cfg_name} | {holdout}")
        fig2.tight_layout()
        fig2.savefig(os.path.join(PLOTS_DIR, f"loss_{cfg_name}_{holdout}.png"), dpi=100)
        plt.close(fig2)

        result_entry = {
            "config": cfg_name, "architecture": "BiLSTM",
            "balance": balance, "hidden": hidden, "dropout": dropout,
            "lr": lr, "epochs": num_epochs, "batch_size": batch_size,
            "params_M": round(n_params/1e6, 1),
            "test_on": holdout,
            "accuracy": report_dict["accuracy"],
            "f1_macro": report_dict["macro avg"]["f1-score"],
            "f1_weighted": report_dict["weighted avg"]["f1-score"],
            "f1_no": report_dict["no"]["f1-score"],
            "f1_yes": report_dict["yes"]["f1-score"],
            "f1_inconclusive": report_dict["inconclusive"]["f1-score"],
            "final_loss": epoch_losses[-1],
            "train_samples": len(train_df), "test_samples": len(test_df),
            "train_time_s": round(train_time, 1),
        }
        all_results.append(result_entry)

        cfg_log["holdouts"][holdout] = {
            "f1_macro": round(report_dict["macro avg"]["f1-score"], 4),
            "accuracy": round(report_dict["accuracy"], 4),
            "train_time_s": round(train_time, 1),
        }
        cfg_metrics.append(report_dict["macro avg"]["f1-score"])

        pd.DataFrame(all_results).to_csv(
            os.path.join(OUT_DIR, "results_partial.csv"), index=False)

        del model, optimizer, scheduler, criterion
        del train_ds, test_ds, train_ld, test_ld
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    avg_f1 = np.mean(cfg_metrics)
    print(f"\n  CONFIG AVG F1-macro: {avg_f1:.4f}")
    cfg_log["avg_f1_macro"] = round(avg_f1, 4)
    run_log["configs"].append(cfg_log)

# ---------------------------------------------------------------------------
# Final results
# ---------------------------------------------------------------------------
run_log["total_runtime_h"] = round((time.time() - t_start_total) / 3600, 2)

with open(os.path.join(OUT_DIR, f"run_log_{run_timestamp}.json"), "w") as f:
    json.dump(run_log, f, indent=2, default=str)

results_df = pd.DataFrame(all_results)
results_df.to_csv(os.path.join(OUT_DIR, "bilstm_all_results.csv"), index=False)

summary = (
    results_df
    .groupby(["config", "balance", "hidden", "dropout", "lr", "epochs"])
    .agg(
        avg_f1_macro=("f1_macro", "mean"), std_f1_macro=("f1_macro", "std"),
        avg_accuracy=("accuracy", "mean"),
        avg_f1_no=("f1_no", "mean"), avg_f1_yes=("f1_yes", "mean"),
        avg_f1_inconclusive=("f1_inconclusive", "mean"),
        avg_train_time=("train_time_s", "mean"),
    )
    .reset_index().sort_values("avg_f1_macro", ascending=False)
)
summary.to_csv(os.path.join(OUT_DIR, "bilstm_summary.csv"), index=False)

print(f"\n{'='*80}")
print("BiLSTM SUMMARY")
print(f"{'='*80}")
print(summary.to_string(index=False))

best = summary.iloc[0]
print(f"\nBest: {best['config']} — Avg F1-macro={best['avg_f1_macro']:.4f} ± {best['std_f1_macro']:.4f}")

best_cfg_name = best["config"]
best_rows = results_df[results_df["config"] == best_cfg_name]

print(f"\n| {'LLM':30s} | {'Accuracy':10s} | {'F1 macro':10s} | {'F1 no':8s} | {'F1 yes':8s} | {'F1 inc':8s} |")
print(f"| {'-'*30} | {'-'*10} | {'-'*10} | {'-'*8} | {'-'*8} | {'-'*8} |")
for _, r in best_rows.iterrows():
    print(f"| {r['test_on']:30s} | {r['accuracy']:.4f}     | {r['f1_macro']:.4f}     | {r['f1_no']:.4f} | {r['f1_yes']:.4f} | {r['f1_inconclusive']:.4f} |")
print(f"| {'Avg F1-macro':30s} |            | {best_rows['f1_macro'].mean():.4f}     |        |        |        |")

print(f"\nTotal runtime: {(time.time()-t_start_total)/3600:.1f}h")
print(f"Results saved to: {OUT_DIR}/")

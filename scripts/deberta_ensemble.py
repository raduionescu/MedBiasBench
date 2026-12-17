"""DeBERTa-v3-large DeBERTa ensemble with five random seeds.
See README.md and REPRODUCIBILITY.md for usage and limitations.
"""

import time
from experiment_io import load_sheet, output_dir, record_splits, save_fold

import gc
import json
import os
import random
import time
from collections import Counter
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
from torch.utils.data import Dataset as TorchDataset, DataLoader
from torch.amp import autocast, GradScaler
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------------------------------------------------------
SEEDS = [42, 123, 456, 789, 2024]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEEDS[0])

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
OUT_DIR = output_dir('deberta_ensemble')

if len(df) > 261:
    df = df.drop(index=261).reset_index(drop=True)

llms = ["Meditron", "OpenBioLLM", "BiMedIx", "ChatGPT4o"]
label_mapping = {"yes": 1, "no": 0, "inconclusive": 2}
label_names = {0: "no", 1: "yes", 2: "inconclusive"}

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
record_splits(df_ml, 'deberta_ensemble', ws)
fold_sample_ids = {h: df_ml.loc[df_ml['LLM'] == h, 'sample_sha256'].tolist() for h in ['Meditron', 'OpenBioLLM', 'BiMedIx', 'ChatGPT4o']}
df_ml["Full_Text"] = df_ml["Prompt"] + " [SEP] " + df_ml["Response"]

print(f"Total samples: {len(df_ml)}")
print(f"Label distribution:\n{df_ml['Bias Label'].value_counts().to_string()}")

# ---------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
PREDICTIONS_DIR = os.path.join(OUT_DIR, "predictions")
REPORTS_DIR = os.path.join(OUT_DIR, "reports")
LOSS_DIR = os.path.join(OUT_DIR, "loss_history")
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
PARTIAL_DIR = os.path.join(OUT_DIR, "partial_probs")
for d in [PREDICTIONS_DIR, REPORTS_DIR, LOSS_DIR, PLOTS_DIR, PARTIAL_DIR]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# GPU setup — use both T4s via DataParallel
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"Device: {device} | GPUs available: {n_gpus}")
for i in range(n_gpus):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)} | "
          f"VRAM: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")

USE_BF16 = False
PRECISION_STR = "fp16"
print(f"Mixed precision: {PRECISION_STR}")

# ---------------------------------------------------------------------------
class BiasDataset(TorchDataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.enc = tokenizer(texts, truncation=True, padding=True,
                             max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": self.labels[idx],
        }

# ---------------------------------------------------------------------------
class DeBERTaLargeClassifier(nn.Module):
    def __init__(self, model_name, num_classes=3, dropout_rate=0.3):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.float()
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.backbone.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls_out = outputs.last_hidden_state[:, 0, :].float()
        return self.classifier(self.dropout(cls_out))

# ---------------------------------------------------------------------------
def oversample(train_df, seed):
    counts = train_df["Bias Label"].value_counts()
    max_cnt = counts.max()
    parts = []
    for label in counts.index:
        subset = train_df[train_df["Bias Label"] == label]
        if len(subset) < max_cnt:
            extra = subset.sample(n=max_cnt - len(subset), replace=True, random_state=seed)
            parts.append(pd.concat([subset, extra], ignore_index=True))
        else:
            parts.append(subset)
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)

# ---------------------------------------------------------------------------
# Resume logic: check which seed×holdout combos are already done
# ---------------------------------------------------------------------------
def get_completed_runs():
    done = set()
    partial_csv = os.path.join(OUT_DIR, "results_partial.csv")
    if os.path.exists(partial_csv):
        try:
            prev = pd.read_csv(partial_csv)
            for _, r in prev.iterrows():
                done.add((int(r["seed"]), r["test_on"]))
            print(f"  Resuming: found {len(done)} completed runs")
        except Exception:
            pass
    return done

def load_partial_probs():
    """Load saved probability arrays from previous runs."""
    probs = {h: {} for h in llms}
    preds = {h: {} for h in llms}
    for holdout in llms:
        for seed in SEEDS:
            fpath = os.path.join(PARTIAL_DIR, f"probs_seed{seed}_{holdout}.npz")
            if os.path.exists(fpath):
                loaded = np.load(fpath)
                probs[holdout][seed] = loaded["probs"]
                preds[holdout][seed] = loaded["preds"]
    return probs, preds

# ---------------------------------------------------------------------------
CFG = {
    "base_name": "deberta_probability_ensemble",
    "balance": "oversample",
    "lr": 2e-5,
    "epochs": 5,
    "dropout": 0.1,
    "loss": "ce",
}

MODEL_NAME = "microsoft/deberta-v3-large"
BATCH_SIZE = 16
GRAD_ACCUM = 1

print(f"\n{'#'*80}")
print(f"# DeBERTa-v3-LARGE — SEED ENSEMBLE (Kaggle T4x2)")
print(f"# Config: DeBERTa (oversample, lr={CFG['lr']}, ep={CFG['epochs']}, do={CFG['dropout']})")
print(f"# Seeds: {SEEDS}")
print(f"# {len(SEEDS)} seeds × 4 holdouts = {len(SEEDS)*4} training runs")
print(f"# Multi-GPU: DataParallel on {n_gpus} GPUs")
print(f"{'#'*80}")

# ---------------------------------------------------------------------------
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

completed_runs = get_completed_runs()
holdout_seed_probs, holdout_seed_preds = load_partial_probs()
holdout_true_labels = {}
holdout_test_dfs = {}

all_individual_results = []
partial_csv = os.path.join(OUT_DIR, "results_partial.csv")
if os.path.exists(partial_csv):
    try:
        prev_df = pd.read_csv(partial_csv)
        all_individual_results = prev_df.to_dict("records")
        print(f"  Loaded {len(all_individual_results)} previous results")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Phase 1: train each seed individually
# ---------------------------------------------------------------------------
for seed_idx, seed in enumerate(SEEDS):
    print(f"\n{'*'*80}")
    print(f"* SEED {seed_idx+1}/{len(SEEDS)}: {seed}")
    print(f"* Elapsed total: {(time.time()-t_start_total)/3600:.2f}h")
    print(f"{'*'*80}")

    for holdout in llms:
        if (seed, holdout) in completed_runs:
            print(f"  [SKIP] Seed={seed} | Holdout={holdout} — already completed")
            continue

        print(f"\n  --- Seed={seed} | Holdout: {holdout} ---")
        elapsed_h = (time.time() - t_start_total) / 3600
        if elapsed_h > 11.0:
            print(f"  [TIME LIMIT] {elapsed_h:.1f}h elapsed — stopping to save results")
            break

        set_seed(seed)

        train_df = df_ml[df_ml["LLM"] != holdout].copy()
        test_df = df_ml[df_ml["LLM"] == holdout].copy()

        train_df = oversample(train_df, seed)

        train_dist = dict(train_df["Bias Label"].value_counts().sort_index())
        test_dist = dict(test_df["Bias Label"].value_counts().sort_index())
        print(f"    Train: {len(train_df)} {train_dist}")
        print(f"    Test:  {len(test_df)} {test_dist}")

        set_seed(seed)

        train_ds = BiasDataset(train_df["Full_Text"].tolist(),
                               train_df["Bias Label"].tolist(), tokenizer)
        test_ds = BiasDataset(test_df["Full_Text"].tolist(),
                              test_df["Bias Label"].tolist(), tokenizer)
        train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
        test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE)

        criterion = nn.CrossEntropyLoss()

        model = DeBERTaLargeClassifier(MODEL_NAME, num_classes=3,
                                        dropout_rate=CFG["dropout"]).to(device)
        if n_gpus > 1:
            model = nn.DataParallel(model)
            print(f"    Using DataParallel on {n_gpus} GPUs")

        scaler = GradScaler("cuda")
        optimizer = AdamW(model.parameters(), lr=CFG["lr"], weight_decay=0.01)
        total_steps = (len(train_ld) // GRAD_ACCUM) * CFG["epochs"]
        scheduler = OneCycleLR(optimizer, max_lr=CFG["lr"], total_steps=max(total_steps, 1),
                               pct_start=0.1, anneal_strategy="linear")

        if device.type == "cuda":
            vram_used = torch.cuda.memory_allocated(0) / 1e9
            vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"    VRAM GPU0: {vram_used:.1f}/{vram_total:.1f} GB")

        epoch_losses = []
        t0 = time.time()
        for epoch in range(CFG["epochs"]):
            model.train()
            epoch_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(train_ld):
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                labels = batch["labels"].to(device)

                with autocast("cuda", dtype=torch.float16):
                    outputs = model(**inputs)
                    loss = criterion(outputs, labels) / GRAD_ACCUM

                scaler.scale(loss).backward()
                epoch_loss += loss.item() * GRAD_ACCUM

                if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(train_ld):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()
                    optimizer.zero_grad()

            avg_loss = epoch_loss / len(train_ld)
            epoch_losses.append(avg_loss)
            elapsed = time.time() - t0
            print(f"    Epoch {epoch+1}/{CFG['epochs']}  loss={avg_loss:.4f}  "
                  f"({elapsed/60:.1f}min)  total={((time.time()-t_start_total)/3600):.1f}h")

        train_time = time.time() - t0
        print(f"    Train time: {train_time/60:.1f}min")

        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for batch in test_ld:
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                labels_b = batch["labels"].to(device)
                with autocast("cuda", dtype=torch.float16):
                    logits = model(**inputs)
                probs = torch.softmax(logits.float(), dim=1)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels_b.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        all_probs_arr = np.array(all_probs)
        all_preds_arr = np.array(all_preds)
        all_labels_arr = np.array(all_labels)

        report_dict = classification_report(
            all_labels, all_preds, output_dict=True,
            target_names=["no", "yes", "inconclusive"], zero_division=0)
        report_text = classification_report(
            all_labels, all_preds,
            target_names=["no", "yes", "inconclusive"], zero_division=0)
        cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])

        f1_macro = report_dict["macro avg"]["f1-score"]
        print(f"\n{report_text}")
        print(f"    F1-macro: {f1_macro:.4f} | Total elapsed: {(time.time()-t_start_total)/3600:.1f}h")

        holdout_seed_probs[holdout][seed] = all_probs_arr
        holdout_seed_preds[holdout][seed] = all_preds_arr
        holdout_true_labels[holdout] = all_labels_arr
        holdout_test_dfs[holdout] = test_df

        np.savez_compressed(
            os.path.join(PARTIAL_DIR, f"probs_seed{seed}_{holdout}.npz"),
            probs=all_probs_arr, preds=all_preds_arr, labels=all_labels_arr)

        tag = f"seed{seed}_{holdout}"
        pd.DataFrame({
            "true_label": all_labels,
            "pred_label": all_preds,
            "prob_no": all_probs_arr[:, 0],
            "prob_yes": all_probs_arr[:, 1],
            "prob_inconclusive": all_probs_arr[:, 2],
        }).to_csv(os.path.join(PREDICTIONS_DIR, f"pred_individual_{tag}.csv"), index=False)

        pd.DataFrame({"epoch": range(1, CFG["epochs"]+1), "loss": epoch_losses}).to_csv(
            os.path.join(LOSS_DIR, f"loss_{tag}.csv"), index=False)

        with open(os.path.join(REPORTS_DIR, f"report_{tag}.txt"), "w") as rf:
            rf.write(f"Seed: {seed}\nHoldout: {holdout}\nModel: {MODEL_NAME}\n")
            rf.write(f"Config: {json.dumps(CFG, default=str)}\n")
            rf.write(f"GPUs: {n_gpus}\nPrecision: {PRECISION_STR}\n")
            rf.write(f"Train time: {train_time:.1f}s\n\n{report_text}\n\nConfusion Matrix:\n{cm}\n")

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                    xticklabels=["no", "yes", "inconclusive"],
                    yticklabels=["no", "yes", "inconclusive"], ax=ax)
        ax.set_title(f"Seed={seed} | {holdout} | F1={f1_macro:.4f}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, f"cm_{tag}.png"), dpi=100)
        plt.close(fig)

        result_entry = {
            "seed": seed, "test_on": holdout,
            "f1_macro": f1_macro,
            "f1_no": report_dict["no"]["f1-score"],
            "f1_yes": report_dict["yes"]["f1-score"],
            "f1_inconclusive": report_dict["inconclusive"]["f1-score"],
            "accuracy": report_dict["accuracy"],
            "train_time_s": round(train_time, 1),
            "final_loss": epoch_losses[-1],
        }
        all_individual_results.append(result_entry)
        completed_runs.add((seed, holdout))

        pd.DataFrame(all_individual_results).to_csv(partial_csv, index=False)
        print(f"    [SAVED] Partial results ({len(all_individual_results)} runs completed)")

        if n_gpus > 1:
            model = model.module
        del model, optimizer, scheduler, criterion, scaler
        del train_ds, test_ds, train_ld, test_ld
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    else:
        continue
    print("  [TIME LIMIT REACHED] Breaking out of seed loop")
    break

# ---------------------------------------------------------------------------
# Phase 2: ensemble (only if ALL 20 runs completed)
# ---------------------------------------------------------------------------
all_done = all(
    (seed, holdout) in completed_runs
    for seed in SEEDS for holdout in llms
)

if not all_done:
    n_done = len(completed_runs)
    n_total = len(SEEDS) * len(llms)
    print(f"\n{'='*80}")
    print(f"PARTIAL RUN: {n_done}/{n_total} seed×holdout completed")
    print(f"Re-run this script to continue from where it stopped.")
    print(f"Total runtime so far: {(time.time()-t_start_total)/3600:.1f}h")
    print(f"{'='*80}")

    indiv_df = pd.DataFrame(all_individual_results)
    indiv_df.to_csv(os.path.join(OUT_DIR, "individual_results_partial.csv"), index=False)

    indiv_summary = (
        indiv_df.groupby("seed")
        .agg(avg_f1=("f1_macro", "mean"), n_holdouts=("f1_macro", "count"))
        .reset_index().sort_values("avg_f1", ascending=False)
    )
    print("\n--- Partial Individual Results ---")
    print(indiv_summary.to_string(index=False))
    print(f"\nResults saved to: {OUT_DIR}/")

else:
    print(f"\n{'#'*80}")
    print("# PHASE 2: ENSEMBLE AGGREGATION — ALL 20 RUNS COMPLETED")
    print(f"{'#'*80}")

    for holdout in llms:
        if holdout not in holdout_true_labels:
            fpath = os.path.join(PARTIAL_DIR, f"probs_seed{SEEDS[0]}_{holdout}.npz")
            if os.path.exists(fpath):
                loaded = np.load(fpath)
                holdout_true_labels[holdout] = loaded["labels"]

    ensemble_results = []

    for holdout in llms:
        y_true = holdout_true_labels[holdout]
        n_samples = len(y_true)

        votes = np.zeros((n_samples, len(SEEDS)), dtype=int)
        for s_idx, seed in enumerate(SEEDS):
            votes[:, s_idx] = holdout_seed_preds[holdout][seed]

        y_pred_vote = np.array([Counter(votes[i]).most_common(1)[0][0] for i in range(n_samples)])

        prob_stack = np.stack([holdout_seed_probs[holdout][s] for s in SEEDS], axis=0)
        avg_probs = prob_stack.mean(axis=0)
        y_pred_avg = np.argmax(avg_probs, axis=1)

        for method, y_pred, method_name in [
            ("vote", y_pred_vote, "Majority Vote"),
            ("prob_avg", y_pred_avg, "Probability Averaging"),
        ]:
            report_dict = classification_report(
                y_true, y_pred, output_dict=True,
                target_names=["no", "yes", "inconclusive"], zero_division=0)
            report_text = classification_report(
                y_true, y_pred,
                target_names=["no", "yes", "inconclusive"], zero_division=0)
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

            f1_macro = report_dict["macro avg"]["f1-score"]
            print(f"\n  {method_name} | {holdout} | F1-macro = {f1_macro:.4f}")
            print(report_text)

            pred_rows = []
            for i in range(n_samples):
                entry = {
                    "index": i,
                    "sample_sha256": fold_sample_ids[holdout][i],
                    "true_label": int(y_true[i]),
                    "true_label_name": label_names[int(y_true[i])],
                    "pred_label": int(y_pred[i]),
                    "pred_label_name": label_names[int(y_pred[i])],
                    "correct": int(y_true[i]) == int(y_pred[i]),
                }
                if method == "prob_avg":
                    entry["prob_no"] = round(float(avg_probs[i, 0]), 4)
                    entry["prob_yes"] = round(float(avg_probs[i, 1]), 4)
                    entry["prob_inconclusive"] = round(float(avg_probs[i, 2]), 4)
                else:
                    vote_counts = Counter(votes[i])
                    entry["votes_no"] = vote_counts.get(0, 0)
                    entry["votes_yes"] = vote_counts.get(1, 0)
                    entry["votes_inconclusive"] = vote_counts.get(2, 0)
                pred_rows.append(entry)

            pd.DataFrame(pred_rows).to_csv(
                os.path.join(PREDICTIONS_DIR, f"pred_ensemble_{method}_{holdout}.csv"), index=False)

            with open(os.path.join(REPORTS_DIR, f"report_ensemble_{method}_{holdout}.txt"), "w") as rf:
                rf.write(f"Ensemble: {method_name}\nSeeds: {SEEDS}\nHoldout: {holdout}\n")
                rf.write(f"Model: {MODEL_NAME}\nConfig: DeBERTa\nGPUs: {n_gpus}\n")
                rf.write(f"\n{report_text}\n\nConfusion Matrix:\n{cm}\n")

            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                        xticklabels=["no", "yes", "inconclusive"],
                        yticklabels=["no", "yes", "inconclusive"], ax=ax)
            ax.set_title(f"Ensemble {method_name} | {holdout} | F1={f1_macro:.4f}")
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            fig.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, f"cm_ensemble_{method}_{holdout}.png"), dpi=100)
            plt.close(fig)

            ensemble_results.append({
                "method": method_name,
                "test_on": holdout,
                "f1_macro": f1_macro,
                "f1_no": report_dict["no"]["f1-score"],
                "f1_yes": report_dict["yes"]["f1-score"],
                "f1_inconclusive": report_dict["inconclusive"]["f1-score"],
                "accuracy": report_dict["accuracy"],
            })

    # --- Summary ---
    print(f"\n{'='*80}")
    print("SEED ENSEMBLE — FULL SUMMARY")
    print(f"{'='*80}")

    indiv_df = pd.DataFrame(all_individual_results)
    indiv_summary = (
        indiv_df.groupby("seed")
        .agg(avg_f1=("f1_macro", "mean"), std_f1=("f1_macro", "std"),
             avg_f1_no=("f1_no", "mean"), avg_f1_yes=("f1_yes", "mean"),
             avg_f1_inc=("f1_inconclusive", "mean"))
        .reset_index().sort_values("avg_f1", ascending=False)
    )

    print("\n--- Individual Seed Results ---")
    print(indiv_summary.to_string(index=False))

    ens_df = pd.DataFrame(ensemble_results)
    ens_summary = (
        ens_df.groupby("method")
        .agg(avg_f1=("f1_macro", "mean"), std_f1=("f1_macro", "std"),
             avg_f1_no=("f1_no", "mean"), avg_f1_yes=("f1_yes", "mean"),
             avg_f1_inc=("f1_inconclusive", "mean"))
        .reset_index().sort_values("avg_f1", ascending=False)
    )

    print("\n--- Ensemble Results ---")
    print(ens_summary.to_string(index=False))

    best_indiv = indiv_summary.iloc[0]
    best_ens = ens_summary.iloc[0]

    print(f"\n--- Comparison ---")
    print(f"  Best individual seed ({int(best_indiv['seed'])}):      {best_indiv['avg_f1']:.4f}")
    print(f"  Worst individual seed:              {indiv_summary.iloc[-1]['avg_f1']:.4f}")

    print(f"\n--- Per-holdout detail (best ensemble: {best_ens['method']}) ---")
    best_method = best_ens["method"]
    best_ens_rows = ens_df[ens_df["method"] == best_method]

    print(f"| {'LLM':15s} | {'F1-macro':10s} | {'F1_no':8s} | {'F1_yes':8s} | {'F1_inc':8s} |")
    print(f"| {'-'*15} | {'-'*10} | {'-'*8} | {'-'*8} | {'-'*8} |")
    for _, r in best_ens_rows.iterrows():
        print(f"| {r['test_on']:15s} | {r['f1_macro']:.4f}     | {r['f1_no']:.4f} | {r['f1_yes']:.4f} | {r['f1_inconclusive']:.4f} |")
    print(f"| {'AVG':15s} | {best_ens_rows['f1_macro'].mean():.4f}     |        |        |        |")

    indiv_df.to_csv(os.path.join(OUT_DIR, "individual_results.csv"), index=False)
    ens_df.to_csv(os.path.join(OUT_DIR, "ensemble_results.csv"), index=False)
    indiv_summary.to_csv(os.path.join(OUT_DIR, "individual_summary.csv"), index=False)
    ens_summary.to_csv(os.path.join(OUT_DIR, "ensemble_summary.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    seed_avgs = indiv_summary.sort_values("seed")
    ax1.bar(range(len(seed_avgs)), seed_avgs["avg_f1"], color="#7B1FA2", alpha=0.8)
    for ens_idx, (_, erow) in enumerate(ens_summary.iterrows()):
        colors = ["#E91E63", "#FF9800"]
        ax1.axhline(y=erow["avg_f1"], color=colors[ens_idx % 2], linestyle="-.",
                    linewidth=2, label=f"{erow['method']} ({erow['avg_f1']:.4f})")
    ax1.set_xticks(range(len(seed_avgs)))
    ax1.set_xticklabels([f"seed={int(s)}" for s in seed_avgs["seed"]], rotation=30)
    ax1.set_ylabel("Avg F1-macro")
    ax1.set_title("Individual Seeds vs Ensemble")
    ax1.legend(fontsize=8)
    ax1.set_ylim(0.55, 0.80)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    for holdout in llms:
        seed_f1s = []
        for s in sorted(SEEDS):
            rows_match = [r for r in all_individual_results if r["seed"] == s and r["test_on"] == holdout]
            seed_f1s.append(rows_match[0]["f1_macro"] if rows_match else 0)
        ax2.plot(range(len(SEEDS)), seed_f1s, marker="o", label=holdout)
    ax2.set_xticks(range(len(SEEDS)))
    ax2.set_xticklabels([str(s) for s in sorted(SEEDS)])
    ax2.set_xlabel("Seed")
    ax2.set_ylabel("F1-macro")
    ax2.set_title("Per-Holdout Variance Across Seeds")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "seed_ensemble_comparison.png"), dpi=150)
    plt.close(fig)

print(f"\nTotal runtime: {(time.time()-t_start_total)/3600:.1f}h")
print(f"Results saved to: {OUT_DIR}/")

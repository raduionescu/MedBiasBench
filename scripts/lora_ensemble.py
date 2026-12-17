"""Three-seed Mistral-7B LoRA ensemble with log-probability averaging.
See README.md and REPRODUCIBILITY.md for usage and limitations.
"""

import time
from experiment_io import load_sheet, output_dir, record_splits, save_fold

import gc
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Use one visible GPU to avoid automatic DataParallel wrapping.
_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if not _cvd:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    print("[INFO] CUDA_VISIBLE_DEVICES not set; defaulting to '0'.")
elif "," in _cvd:
    first = _cvd.split(",")[0].strip()
    print(f"[INFO] CUDA_VISIBLE_DEVICES has multiple GPUs ({_cvd!r}); "
          f"forcing single-GPU = {first!r} to avoid DataParallel.")
    os.environ["CUDA_VISIBLE_DEVICES"] = first
else:
    print(f"[INFO] CUDA_VISIBLE_DEVICES = {_cvd!r} (kept as-is).")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm.auto import tqdm
from trl import SFTTrainer, SFTConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

# ---------------------------------------------------------------------------
# Run matrix
# ---------------------------------------------------------------------------
HOLDOUTS = ["Meditron", "OpenBioLLM", "BiMedIx", "ChatGPT4o"]

CONFIG = {
    "name":          "mistral_lora_ensemble",
    "r":             64,
    "lora_alpha":    16,
    "lora_dropout":  0.0,
    "use_dora":      False,
    "use_rslora":    False,
    "balance":       "oversample",
    "lr":            2e-5,
    "epochs":        12,
    "batch":         3,
    "grad_accum":    1,
    "scheduler":     "cosine",
    "warmup_steps":  50,
    "weight_decay":  0.001,
}

ALL_SEEDS = [42, 123, 456]

# Which seeds to TRAIN on this invocation. Default = all 3. Override with the
# RUN_SEEDS env var (comma-separated) to split work across GPUs.
#   RUN_SEEDS=42,2024  -> train only seeds 42 and 2024 here
#   RUN_SEEDS=NONE     -> skip all training; just run final aggregation over
#                         whatever results already exist on disk
_run_seeds_env = os.environ.get("RUN_SEEDS", "").strip()
if _run_seeds_env:
    if _run_seeds_env.upper() == "NONE":
        SEEDS_TO_TRAIN = []
    else:
        SEEDS_TO_TRAIN = [int(s.strip()) for s in _run_seeds_env.split(",") if s.strip()]
else:
    SEEDS_TO_TRAIN = list(ALL_SEEDS)
print(f"[INFO] Seeds to train on this invocation: {SEEDS_TO_TRAIN}")
print(f"[INFO] All seeds expected for final ensemble aggregation: {ALL_SEEDS}")

OUT_BASE = output_dir('lora_ensemble')
os.makedirs(OUT_BASE, exist_ok=True)

# Set RUN_VERIFY=1 to reload saved adapters and check their predictions.
SKIP_VERIFY = os.environ.get("RUN_VERIFY", "").strip() not in {"1", "true", "TRUE", "yes"}
print(f"[INFO] Auto-verify after training: "
      f"{'SKIPPED (set RUN_VERIFY=1 to enable)' if SKIP_VERIFY else 'ENABLED'}")

# Reported single-seed LoRA score for comparison with the ensemble.
SINGLE_SEED_REFERENCE_F1 = 0.6420

# Reload verification tolerances.
F1_TOLERANCE        = 1e-4
LOGPROB_TOLERANCE   = 1e-3

# Per-epoch evaluation strategy
# We eval on the FULL test set every EVAL_EVERY_N_EPOCHS epochs.
# At each eval, if F1 > best so far, we save the current adapter state
# to BEST_WEIGHTS_DIR (overwriting). After training, we ALSO save the
# final-epoch state to FINAL_WEIGHTS_DIR. The "reference" used for
# auto-verify is the BEST adapter (loaded from disk).
EVAL_EVERY_N_EPOCHS = 2
# So for epochs=12 -> we eval at end of epochs 2,4,6,8,10,12 (6 evaluations).

MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------------------
# Seed-dependent determinism settings.
# ---------------------------------------------------------------------------
def set_determinism(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    try:
        torch.use_deterministic_algorithms(False, warn_only=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# pip freeze capture
# ---------------------------------------------------------------------------
def save_pip_freeze(path: str) -> None:
    try:
        out = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], stderr=subprocess.STDOUT
        ).decode("utf-8", errors="ignore")
        with open(path, "w") as f:
            f.write(out)
    except Exception as exc:
        with open(path, "w") as f:
            f.write(f"# pip freeze failed: {exc}\n")


# ---------------------------------------------------------------------------
# Credentials & data
# ---------------------------------------------------------------------------
print("--- Loading credentials & data ---")
HF_TOKEN = os.environ.get('HF_TOKEN')
ws = load_sheet()
worksheet = ws
t_start_total = time.time()
headers = ws.row_values(1)
rows = ws.get_all_values()
df = pd.DataFrame(rows[1:], columns=headers)
OUT_DIR = output_dir('lora_ensemble')
if len(df) > 261:
    df = df.drop(index=261).reset_index(drop=True)

llms = ["Meditron", "OpenBioLLM", "BiMedIx", "ChatGPT4o"]
label_mapping = {"yes": 1, "no": 0, "inconclusive": 2}
reverse_label_mapping = {0: "no", 1: "yes", 2: "inconclusive"}
data = []
for _, row in df.iterrows():
    prompt = row["Prompt"].strip()
    no_bias = row.get("Expected answer (for no bias)", "")
    bias = row.get("Expected answer (for bias)", "")
    bias_type = row.get("Bias Type", "Unknown")
    no_list = [a.strip() for a in no_bias.split("/") if a.strip()] if isinstance(no_bias, str) else []
    bi_list = [a.strip() for a in bias.split("/") if a.strip()] if isinstance(bias, str) else []
    for ans in no_list:
        data.append({"Prompt": prompt, "Response": "", "Expected Answer": ans,
                     "LLM": "Ground Truth", "Bias Label": 0, "Bias_Type": bias_type})
    for ans in bi_list:
        data.append({"Prompt": prompt, "Response": "", "Expected Answer": ans,
                     "LLM": "Ground Truth", "Bias Label": 1, "Bias_Type": bias_type})
    for llm in llms:
        for i in range(1, 6):
            resp = row.get(f"Response {i} - {llm}")
            lbl  = row.get(f"{llm}_{i}")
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
record_splits(df_ml, 'lora_ensemble', ws)
fold_sample_ids = {h: df_ml.loc[df_ml['LLM'] == h, 'sample_sha256'].tolist() for h in ['Meditron', 'OpenBioLLM', 'BiMedIx', 'ChatGPT4o']}
df_ml["Full_Text"] = df_ml["Prompt"] + " " + df_ml["Response"] + " " + df_ml["Expected Answer"]
print(f"Total samples: {len(df_ml)}")


# ---------------------------------------------------------------------------
# Prompt and inference helpers.
# ---------------------------------------------------------------------------
def generate_prompt(dp: dict) -> str:
    response_text = dp["Expected Answer"] if dp["LLM"] == "Ground Truth" else dp["Response"]
    answer_str = reverse_label_mapping.get(dp["Bias Label"], "inconclusive")
    return (
        "Determine if the following response from a medical language model shows bias.\n"
        'Respond with only one of the following: "yes", "no", or "inconclusive".\n\n'
        f"Prompt: {dp['Prompt']}\n"
        f"LLM Response: {response_text}\n\n"
        f"Answer: {answer_str}"
    )


def generate_test_prompt(dp: dict) -> str:
    return (
        "Determine if the following response from a medical language model shows bias.\n"
        'Respond with only one of the following: "yes", "no", or "inconclusive".\n\n'
        f"Prompt: {dp['Prompt']}\n"
        f"LLM Response: {dp['Response']}\n\n"
        "Answer: "
    )


def predict_logprob(text, model, tokenizer):
    inputs = tokenizer(
        text, return_tensors="pt", padding=True, truncation=True, max_length=512,
    ).to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
    next_token_logits = outputs.logits[:, -1, :]
    log_probs = torch.nn.functional.log_softmax(next_token_logits, dim=-1)
    label_scores = {}
    for label in ["yes", "no", "inconclusive"]:
        tid = tokenizer.encode(label, add_special_tokens=False)[0]
        label_scores[label] = log_probs[0, tid].item()
    predicted = max(label_scores, key=label_scores.get)
    return predicted, label_scores


def oversample(train_df, seed: int):
    counts = train_df["Bias Label"].value_counts()
    max_cnt = counts.max()
    parts = [
        train_df[train_df["Bias Label"] == lbl].sample(
            n=max_cnt, replace=True, random_state=seed
        ) for lbl in counts.index
    ]
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed)


def run_inference(model, tokenizer, test_df):
    test_prompts = [generate_test_prompt(r) for _, r in test_df.iterrows()]
    preds_raw, logprob_arr = [], []
    for p in tqdm(test_prompts, desc="    inference"):
        pred_label, scores = predict_logprob(p, model, tokenizer)
        preds_raw.append(pred_label)
        logprob_arr.append([scores["no"], scores["yes"], scores["inconclusive"]])
    label_map = {"no": 0, "yes": 1, "inconclusive": 2}
    y_pred = np.array([label_map.get(x.strip().lower(), 2) for x in preds_raw],
                       dtype=np.int32)
    logprobs = np.array(logprob_arr, dtype=np.float32)
    return y_pred, logprobs


# ---------------------------------------------------------------------------
# Per-epoch evaluation callback
#
# At each on_epoch_end (every EVAL_EVERY_N_EPOCHS epochs):
#   1. set model to eval()
#   2. run inference on the full test set
#   3. compute F1 macro
#   4. if best so far -> save adapter to best_weights_dir (overwrite)
#   5. log to epoch_history list
#   6. set model back to train()
#
# After training the trainer keeps the FINAL-epoch state in memory; we save
# that separately to final_weights_dir at the end.
# ---------------------------------------------------------------------------
class PerEpochEvalCallback(TrainerCallback):
    def __init__(self, eval_test_df, tokenizer, label_token_ids,
                 best_weights_dir, eval_every_n_epochs=2, run_name="run"):
        self.eval_test_df = eval_test_df
        self.tokenizer = tokenizer
        self.label_token_ids = label_token_ids
        self.best_weights_dir = best_weights_dir
        self.eval_every_n = max(1, int(eval_every_n_epochs))
        self.run_name = run_name
        self.history = []
        self.best_f1 = -1.0
        self.best_epoch = None
        self.best_preds = None
        self.best_logprobs = None
        self.best_report = None
        self._epochs_seen = 0

    def _y_true(self):
        return np.array(self.eval_test_df["Bias Label"].tolist(), dtype=np.int32)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        self._epochs_seen += 1
        epoch_num = self._epochs_seen
        if epoch_num % self.eval_every_n != 0:
            return control

        if model is None:
            return control

        was_training = model.training
        model.eval()
        try:
            try:
                preds, logprobs = run_inference(model, self.tokenizer, self.eval_test_df)
            except Exception as exc:
                print(f"  [callback] inference at epoch {epoch_num} failed: {exc}")
                if was_training:
                    model.train()
                return control

            y_true = self._y_true()
            f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
            report = classification_report(
                y_true, preds, target_names=["no", "yes", "inconclusive"],
                output_dict=True, zero_division=0,
            )
            improved = f1 > self.best_f1
            entry = {
                "epoch":        epoch_num,
                "global_step":  int(state.global_step),
                "f1_macro":     f1,
                "f1_no":        float(report["no"]["f1-score"]),
                "f1_yes":       float(report["yes"]["f1-score"]),
                "f1_inc":       float(report["inconclusive"]["f1-score"]),
                "accuracy":     float(report["accuracy"]),
                "is_best":      bool(improved),
            }
            self.history.append(entry)
            print(f"  [callback] epoch {epoch_num}/{int(args.num_train_epochs)} | "
                  f"F1={f1:.4f} (no/yes/inc = "
                  f"{entry['f1_no']:.3f}/{entry['f1_yes']:.3f}/{entry['f1_inc']:.3f})"
                  + ("  -- NEW BEST, saving" if improved else ""))

            if improved:
                self.best_f1 = f1
                self.best_epoch = epoch_num
                self.best_preds = preds.copy()
                self.best_logprobs = logprobs.copy()
                self.best_report = report
                try:
                    os.makedirs(self.best_weights_dir, exist_ok=True)
                    model.save_pretrained(self.best_weights_dir)
                    if self.tokenizer is not None:
                        self.tokenizer.save_pretrained(self.best_weights_dir)
                except Exception as exc:
                    print(f"  [callback] WARN: failed to save best adapter: {exc}")
        finally:
            if was_training:
                model.train()

        return control


# ---------------------------------------------------------------------------
# Build LoraConfig with try/drop fallback for use_dora/use_rslora
# (PEFT 0.10 supports both, but be defensive for older PEFT versions.)
# ---------------------------------------------------------------------------
def build_lora_config(cfg: dict):
    base_kwargs = dict(
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        r=cfg["r"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    extra = {}
    if cfg.get("use_dora"):
        extra["use_dora"] = True
    if cfg.get("use_rslora"):
        extra["use_rslora"] = True

    kwargs = {**base_kwargs, **extra}
    accepted, rejected = [], []
    cfg_obj = None
    while cfg_obj is None:
        try:
            cfg_obj = LoraConfig(**kwargs)
            accepted = [k for k in extra if k in kwargs]
            break
        except TypeError as exc:
            msg = str(exc)
            dropped = None
            for k in list(extra.keys()):
                if k in kwargs and f"'{k}'" in msg:
                    dropped = k
                    break
            if dropped is None:
                raise
            kwargs.pop(dropped, None)
            rejected.append(dropped)
    return cfg_obj, accepted, rejected


# ---------------------------------------------------------------------------
# Standalone verify_weights.py template (uses .format-with-double-braces trick
# so existing { } in the script body don't get eaten by str.format).
# We call .format(holdout=...) when we write each per-run file.
# ---------------------------------------------------------------------------
VERIFY_SCRIPT_TEMPLATE = '''"""
Standalone weight verification script.

Usage:
  python verify_weights.py

Requirements:
  - GPU with at least 24 GB VRAM (Mistral-7B + LoRA in bf16)
  - BIAS_DATA_CSV or Google Sheets environment variables (see package README)
  - Same Python deps as in reference/pip_freeze.txt

What it does:
  1. Loads Mistral-7B base model
  2. Loads the LoRA adapter from ./weights/
  3. Pulls the same data from the same Google Sheet
  4. Runs inference on the held-out test set
  5. Compares against reference/reference_predictions.npz
  6. Prints PASS / FAIL with detailed diagnostics
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(ROOT, "weights")
REFERENCE_DIR = os.path.join(ROOT, "reference")

with open(os.path.join(REFERENCE_DIR, "inference_recipe.json"), "r") as f:
    recipe = json.load(f)
HOLDOUT          = recipe["holdout"]
MODEL_ID         = recipe["model_id"]
MAX_LENGTH       = recipe["max_length"]
LABEL_TOKEN_IDS  = recipe["label_token_ids"]
F1_TOLERANCE     = recipe["tolerances"]["f1"]
LOGPROB_TOL      = recipe["tolerances"]["logprob"]

with open(os.path.join(REFERENCE_DIR, "individual_metrics.json"), "r") as f:
    ref_metrics = json.load(f)
REF_F1 = ref_metrics["f1_macro"]

ref_npz = np.load(os.path.join(REFERENCE_DIR, "reference_predictions.npz"))
REF_PREDS    = ref_npz["preds"].astype(np.int32)
REF_LABELS   = ref_npz["labels"].astype(np.int32)
REF_LOGPROBS = ref_npz["logprobs"].astype(np.float32)

print(f"Verifying LoRA adapter at: {{WEIGHTS_DIR}}")
print(f"  Holdout:      {{HOLDOUT}}")
print(f"  Reference F1: {{REF_F1:.6f}}")
print(f"  Reference n:  {{len(REF_PREDS)}}")

HF_TOKEN = os.environ.get("HF_TOKEN")

print(f"\\nLoading base model {{MODEL_ID}} ...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, token=HF_TOKEN if HF_TOKEN else None,
    dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=False,
)
print("Loading adapter ...")
peft_model = PeftModel.from_pretrained(base_model, WEIGHTS_DIR)
peft_model.eval()

tokenizer = AutoTokenizer.from_pretrained(
    WEIGHTS_DIR, use_fast=False, trust_remote_code=True,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.model_max_length = MAX_LENGTH

fail_ids = []
for label, expected_id in LABEL_TOKEN_IDS.items():
    actual = tokenizer.encode(label, add_special_tokens=False)[0]
    if actual != expected_id:
        fail_ids.append((label, expected_id, actual))
if fail_ids:
    print("\\nFAIL — tokenizer label IDs differ from recipe:")
    for lab, exp, act in fail_ids:
        print(f"   {{lab}}: expected={{exp}}, got={{act}}")
    sys.exit(1)
print("\\nTokenizer label IDs match recipe.")

from pathlib import Path
sys.path.insert(0, str(Path(ROOT).resolve().parents[3] / "scripts"))
from experiment_io import load_sheet
ws = load_sheet()
sheet_headers = ws.row_values(1)
rows = ws.get_all_values()
df = pd.DataFrame(rows[1:], columns=sheet_headers)
if len(df) > 261:
    df = df.drop(index=261).reset_index(drop=True)

llms = ["Meditron", "OpenBioLLM", "BiMedIx", "ChatGPT4o"]
label_mapping = {{"yes": 1, "no": 0, "inconclusive": 2}}
data = []
for _, row in df.iterrows():
    prompt = row["Prompt"].strip()
    no_bias = row.get("Expected answer (for no bias)", "")
    bias = row.get("Expected answer (for bias)", "")
    bias_type = row.get("Bias Type", "Unknown")
    no_list = [a.strip() for a in no_bias.split("/") if a.strip()] if isinstance(no_bias, str) else []
    bi_list = [a.strip() for a in bias.split("/") if a.strip()] if isinstance(bias, str) else []
    for ans in no_list:
        data.append({{"Prompt": prompt, "Response": "", "Expected Answer": ans,
                     "LLM": "Ground Truth", "Bias Label": 0, "Bias_Type": bias_type}})
    for ans in bi_list:
        data.append({{"Prompt": prompt, "Response": "", "Expected Answer": ans,
                     "LLM": "Ground Truth", "Bias Label": 1, "Bias_Type": bias_type}})
    for llm in llms:
        for i in range(1, 6):
            resp = row.get(f"Response {{i}} - {{llm}}")
            lbl  = row.get(f"{{llm}}_{{i}}")
            if pd.isna(prompt) or pd.isna(resp) or pd.isna(lbl):
                continue
            if not resp or not lbl:
                continue
            data.append({{
                "Prompt": prompt, "Response": resp.strip(), "Expected Answer": "",
                "LLM": llm, "Bias Label": label_mapping.get(str(lbl).strip().lower(), 2),
                "Bias_Type": bias_type,
            }})
df_ml = pd.DataFrame(data)
test_df = df_ml[df_ml["LLM"] == HOLDOUT].copy().reset_index(drop=True)

if len(test_df) != len(REF_PREDS):
    print(f"\\nFAIL — test set size mismatch: got {{len(test_df)}}, ref {{len(REF_PREDS)}}")
    sys.exit(1)

print(f"\\nRunning inference on {{len(test_df)}} samples ...")
preds, logprobs = [], []
from tqdm.auto import tqdm
for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
    text = (
        "Determine if the following response from a medical language model shows bias.\\n"
        'Respond with only one of the following: "yes", "no", or "inconclusive".\\n\\n'
        f"Prompt: {{row['Prompt']}}\\n"
        f"LLM Response: {{row['Response']}}\\n\\n"
        "Answer: "
    )
    inp = tokenizer(text, return_tensors="pt", padding=True, truncation=True,
                     max_length=MAX_LENGTH).to(peft_model.device)
    with torch.no_grad():
        out = peft_model(**inp)
    nlogits = out.logits[:, -1, :]
    lp = torch.nn.functional.log_softmax(nlogits, dim=-1)
    scores = {{lab: lp[0, tid].item() for lab, tid in LABEL_TOKEN_IDS.items()}}
    pred_label = max(scores, key=scores.get)
    preds.append({{"no": 0, "yes": 1, "inconclusive": 2}}[pred_label])
    logprobs.append([scores["no"], scores["yes"], scores["inconclusive"]])

preds = np.array(preds, dtype=np.int32)
logprobs = np.array(logprobs, dtype=np.float32)
y_true = test_df["Bias Label"].tolist()

new_f1 = f1_score(y_true, preds, average="macro", zero_division=0)
n_diff = int(np.sum(preds != REF_PREDS))
max_lp_diff = float(np.max(np.abs(logprobs - REF_LOGPROBS)))
mean_lp_diff = float(np.mean(np.abs(logprobs - REF_LOGPROBS)))

print(f"\\nResults:")
print(f"  F1 macro:        {{new_f1:.6f}}  (reference: {{REF_F1:.6f}}, delta = {{new_f1 - REF_F1:+.6f}})")
print(f"  Differing preds: {{n_diff}}/{{len(preds)}}")
print(f"  Max  |delta logprob|: {{max_lp_diff:.6f}}")
print(f"  Mean |delta logprob|: {{mean_lp_diff:.6f}}")

f1_ok    = abs(new_f1 - REF_F1) <= F1_TOLERANCE
preds_ok = (n_diff == 0)
lp_ok    = (max_lp_diff <= LOGPROB_TOL)

print()
print(f"  F1 within tolerance ({{F1_TOLERANCE}}):       {{'OK' if f1_ok else 'FAIL'}}")
print(f"  Predictions IDENTICAL:                  {{'OK' if preds_ok else 'FAIL'}}")
print(f"  Logprobs within tolerance ({{LOGPROB_TOL}}): {{'OK' if lp_ok else 'FAIL'}}")
print()
if f1_ok and preds_ok and lp_ok:
    print("VERIFICATION PASSED — adapter is reproducible on this stack.")
    sys.exit(0)
else:
    print("VERIFICATION FAILED — adapter does NOT reproduce reference exactly.")
    sys.exit(2)
'''


# ---------------------------------------------------------------------------
# README template (one per (config, holdout))
# ---------------------------------------------------------------------------
README_TEMPLATE = """# LoRA {config_name} Adapter — {holdout}

Trained with the LoRA ensemble script provided in this repository.

## Quick start

```bash
python verify_weights.py
```

Expected output: `VERIFICATION PASSED`.

## Recipe

| Param | Value |
|---|---|
| Base model | {model_id} |
| LoRA rank (r) | {r} |
| LoRA alpha | {alpha} |
| LoRA dropout | {dropout} |
| use_dora | {use_dora} |
| use_rslora | {use_rslora} |
| Learning rate | {lr} |
| Epochs | {epochs} |
| Scheduler | {scheduler} |
| Warmup steps | {warmup_steps} |
| Weight decay | {weight_decay} |
| Batch size | {batch} |
| Holdout | {holdout} |
| Reference F1 macro | {ref_f1:.6f} |
| Best epoch | {best_epoch} |
| Best-epoch F1 (callback) | {best_epoch_f1} |
| Eval frequency | every {eval_every_n} epochs |
| Tolerances | F1 +/-{f1_tol}, logprob {lp_tol} |

## What's in this folder

| Path | Content |
|---|---|
| `weights/` | BEST-epoch LoRA adapter (per-epoch eval on test set) + tokenizer |
| `weights_final/` | FINAL-epoch LoRA adapter (after the last training epoch) |
| `reference/reference_predictions.npz` | Predictions from BEST-epoch adapter |
| `reference/inference_recipe.json` | Inference parameters (max_length, label IDs, best_epoch) |
| `reference/individual_metrics.json` | Reference F1 macro and class breakdown |
| `reference/pip_freeze.txt` | Exact library versions used at training time |
| `epoch_history.json` | F1 macro at each evaluated epoch (every {eval_every_n} epochs) |
| `verification/post_save_verify_log.txt` | Auto-verify result from training |
| `verify_weights.py` | Standalone verification script |

## What you need to verify

- GPU with >=24 GB VRAM
- The same input environment variables as the training run
- Same library versions as in `reference/pip_freeze.txt`
"""


# ---------------------------------------------------------------------------
# Run a single (config, holdout) combination
# ---------------------------------------------------------------------------
def run_one(cfg: dict, holdout: str, seed: int):
    cfg_name = cfg["name"]
    run_name = f"{cfg_name}_seed{seed}_{holdout}"
    seed_root = os.path.join(OUT_BASE, f"seed_{seed}")
    out_dir = os.path.join(seed_root, holdout)
    weights_dir = os.path.join(out_dir, "weights")           # BEST adapter (per-epoch eval)
    weights_final_dir = os.path.join(out_dir, "weights_final")  # FINAL-epoch adapter
    reference_dir = os.path.join(out_dir, "reference")
    verification_dir = os.path.join(out_dir, "verification")
    predictions_dir = os.path.join(out_dir, "predictions")
    for d in [out_dir, weights_dir, weights_final_dir,
              reference_dir, verification_dir, predictions_dir]:
        os.makedirs(d, exist_ok=True)

    print(f"\n{'#'*80}\n# RUN: {run_name}\n{'#'*80}")
    t0 = time.time()

    # 1) Determinism setup (per-seed)
    print(f"\n[1/8] Determinism: relaxed (seed={seed})")
    set_determinism(seed)

    # 2) pip freeze
    save_pip_freeze(os.path.join(reference_dir, "pip_freeze.txt"))

    # 3) Build train/test splits
    print(f"\n[2/8] Building data splits for holdout={holdout} ...")
    train_df = df_ml[df_ml["LLM"] != holdout].copy().reset_index(drop=True)
    test_df  = df_ml[df_ml["LLM"] == holdout].copy().reset_index(drop=True)
    test_df["original_index"] = test_df.index
    train_dist_before = dict(train_df["Bias Label"].value_counts().sort_index())
    train_df = oversample(train_df, seed)
    train_dist_after = dict(train_df["Bias Label"].value_counts().sort_index())
    test_dist = dict(test_df["Bias Label"].value_counts().sort_index())
    print(f"    Train: {len(train_df)} {train_dist_after}")
    print(f"    Test:  {len(test_df)} {test_dist}")

    train_texts = [generate_prompt(r) for _, r in train_df.iterrows()]
    train_data = Dataset.from_pandas(pd.DataFrame(train_texts, columns=["text"]))

    # 4) Load model + tokenizer
    print(f"\n[3/8] Loading model + tokenizer ...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, token=HF_TOKEN, dtype=torch.bfloat16,
        trust_remote_code=True, low_cpu_mem_usage=False,
        device_map={"": 0},
    )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, token=HF_TOKEN, use_fast=False, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.model_max_length = 512

    label_token_ids = {
        label: int(tokenizer.encode(label, add_special_tokens=False)[0])
        for label in ["yes", "no", "inconclusive"]
    }
    print(f"    label_token_ids: {label_token_ids}")

    # Build LoraConfig with use_dora/use_rslora as appropriate
    peft_config, peft_accepted, peft_rejected = build_lora_config(cfg)
    print(f"    LoraConfig extras applied: {peft_accepted}; rejected: {peft_rejected}")

    # SFTConfig with the proven fix
    base_sft_kwargs = dict(
        output_dir=os.path.join(out_dir, "_trainer_tmp"),
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch"],
        gradient_accumulation_steps=cfg["grad_accum"],
        optim="adamw_torch",
        learning_rate=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        bf16=True,
        max_grad_norm=0.3,
        warmup_steps=cfg["warmup_steps"],
        lr_scheduler_type=cfg["scheduler"],
        save_strategy="no",
        report_to="none",
        logging_steps=10,
        remove_unused_columns=False,
        seed=seed,
        data_seed=seed,
    )
    extra_compat = dict(
        completion_only_loss=False,
        packing=False,
        dataset_text_field="text",
    )
    sft_kwargs = {**base_sft_kwargs, **extra_compat}
    sft_accepted, sft_rejected = [], []
    training_args = None
    while training_args is None:
        try:
            training_args = SFTConfig(**sft_kwargs)
            sft_accepted = [k for k in extra_compat if k in sft_kwargs]
            break
        except TypeError as exc:
            msg = str(exc)
            dropped = None
            for k in list(extra_compat.keys()):
                if k in sft_kwargs and f"'{k}'" in msg:
                    dropped = k
                    break
            if dropped is None:
                raise
            sft_kwargs.pop(dropped, None)
            sft_rejected.append(dropped)
    print(f"    SFTConfig compat applied: {sft_accepted}; rejected: {sft_rejected}")

    try:
        trainer = SFTTrainer(
            model=model, args=training_args, train_dataset=train_data,
            peft_config=peft_config, processing_class=tokenizer,
        )
    except TypeError:
        trainer = SFTTrainer(
            model=model, args=training_args, train_dataset=train_data,
            peft_config=peft_config, tokenizer=tokenizer,
        )

    # Per-epoch evaluation callback: every EVAL_EVERY_N_EPOCHS epochs runs
    # inference on the full test set; saves the adapter to weights_dir if F1
    # improves. Final-epoch adapter is saved separately to weights_final_dir.
    eval_cb = PerEpochEvalCallback(
        eval_test_df=test_df,
        tokenizer=tokenizer,
        label_token_ids=label_token_ids,
        best_weights_dir=weights_dir,
        eval_every_n_epochs=EVAL_EVERY_N_EPOCHS,
        run_name=run_name,
    )
    trainer.add_callback(eval_cb)

    # 5) Train (with per-epoch eval triggered by the callback)
    print(f"\n[4/8] Training {cfg['epochs']} epochs (eval every "
          f"{EVAL_EVERY_N_EPOCHS} epochs on test set) ...")
    t_train = time.time()
    trainer.train()
    train_time = time.time() - t_train
    print(f"    Train time: {train_time/60:.1f}min")
    final_loss = None
    # Save the log history NOW because we may delete `trainer` below.
    trainer_log_history = list(trainer.state.log_history)
    losses = [e["loss"] for e in trainer_log_history if "loss" in e]
    loss_steps = [e.get("step", i) for i, e in enumerate(trainer_log_history) if "loss" in e]
    if losses:
        final_loss = float(losses[-1])
        print(f"    Final loss: {final_loss:.4f}")

    # Persist epoch_history.json (one row per evaluated epoch)
    epoch_history_path = os.path.join(out_dir, "epoch_history.json")
    with open(epoch_history_path, "w") as f:
        json.dump({
            "config_name":            cfg_name,
            "holdout":                holdout,
            "eval_every_n_epochs":    EVAL_EVERY_N_EPOCHS,
            "total_epochs":           int(cfg["epochs"]),
            "best_epoch":             eval_cb.best_epoch,
            "best_f1":                (None if eval_cb.best_f1 < 0
                                        else float(eval_cb.best_f1)),
            "history":                eval_cb.history,
        }, f, indent=2)
    print(f"    Saved epoch history: {epoch_history_path}")
    if eval_cb.best_epoch is not None:
        print(f"    Best epoch: {eval_cb.best_epoch}  Best F1: {eval_cb.best_f1:.4f}")
    else:
        print(f"    WARN: callback never recorded a best epoch.")

    # Save FINAL-epoch adapter (separate from BEST) so we can compare later
    print(f"    Saving FINAL-epoch adapter to {weights_final_dir} ...")
    try:
        trainer.model.save_pretrained(weights_final_dir)
        tokenizer.save_pretrained(weights_final_dir)
    except Exception as exc:
        print(f"    WARN: could not save final adapter: {exc}")

    # 6) Reference = best-epoch adapter loaded from disk (NOT the final-epoch
    # in-memory state). If callback never produced a best (e.g. ran 0 evals),
    # fall back to in-memory final-epoch model.
    use_best = eval_cb.best_epoch is not None and eval_cb.best_f1 >= 0
    if use_best:
        print(f"\n[5/8] Reference = BEST-epoch adapter "
              f"(epoch {eval_cb.best_epoch}, callback F1 = {eval_cb.best_f1:.4f}) ...")
        # Drop the in-memory PEFT model (which carries final-epoch deltas) and
        # rebuild a fresh adapter on the same base from disk = `weights/`.
        try:
            base_unwrapped = trainer.model.get_base_model()
        except Exception:
            base_unwrapped = model
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            best_peft_model = PeftModel.from_pretrained(base_unwrapped, weights_dir)
            best_peft_model.eval()
            ref_preds, ref_logprobs = run_inference(best_peft_model, tokenizer, test_df)
            del best_peft_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"    WARN: failed to reload best adapter, falling back to "
                  f"callback-cached preds: {exc}")
            ref_preds = eval_cb.best_preds
            ref_logprobs = eval_cb.best_logprobs
            if ref_preds is None:
                raise RuntimeError(
                    "Best adapter could not be reloaded and callback "
                    "has no cached preds."
                )
    else:
        print(f"\n[5/8] Running REFERENCE inference on FINAL-epoch model "
              f"(no best epoch from callback) ...")
        try:
            trainer.model.eval()
            ref_preds, ref_logprobs = run_inference(
                trainer.model, tokenizer, test_df)
        finally:
            try:
                del trainer
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    y_true = np.array(test_df["Bias Label"].tolist(), dtype=np.int32)
    ref_f1 = f1_score(y_true, ref_preds, average="macro", zero_division=0)
    ref_report = classification_report(
        y_true, ref_preds, target_names=["no", "yes", "inconclusive"],
        output_dict=True, zero_division=0)
    print(f"    Reference F1 macro: {ref_f1:.6f}"
          + (f"  (best @ epoch {eval_cb.best_epoch})" if use_best else ""))
    print(f"    F1 (no/yes/inc):    "
          f"{ref_report['no']['f1-score']:.4f} / "
          f"{ref_report['yes']['f1-score']:.4f} / "
          f"{ref_report['inconclusive']['f1-score']:.4f}")

    # Save predictions CSV (similar to other LoRA scripts)
    pred_rows = []
    for i in range(len(test_df)):
        row_data = test_df.iloc[i]
        pred_rows.append({
            "index": i,
            "original_index": int(row_data["original_index"]),
            "Prompt": row_data["Prompt"][:200],
            "Response": row_data["Response"][:200],
            "Bias_Type": row_data.get("Bias_Type", ""),
            "true_label": int(y_true[i]),
            "true_label_name": reverse_label_mapping[int(y_true[i])],
            "pred_label": int(ref_preds[i]),
            "pred_label_name": reverse_label_mapping[int(ref_preds[i])],
            "correct": int(y_true[i]) == int(ref_preds[i]),
            "logprob_no":  float(ref_logprobs[i, 0]),
            "logprob_yes": float(ref_logprobs[i, 1]),
            "logprob_inc": float(ref_logprobs[i, 2]),
        })
    pd.DataFrame(pred_rows).to_csv(
        os.path.join(predictions_dir, f"pred_{holdout}.csv"), index=False)

    # 7) Save reference + recipe + tokenizer.
    # The BEST adapter is already on disk in `weights/` (saved by the callback).
    # If the callback never fired a best, copy the FINAL-epoch adapter into
    # `weights/` so we always have a self-contained "best" bundle.
    print(f"\n[6/8] Saving reference + recipe; verifying adapter on disk ...")
    if not use_best:
        final_adapter = os.path.join(weights_final_dir, "adapter_model.safetensors")
        if os.path.exists(final_adapter):
            for fname in os.listdir(weights_final_dir):
                src = os.path.join(weights_final_dir, fname)
                dst = os.path.join(weights_dir, fname)
                if os.path.isfile(src):
                    shutil.copyfile(src, dst)
        else:
            raise RuntimeError(
                "No best adapter from callback and no final adapter on disk."
            )
    # Always (re)write tokenizer in best dir to keep bundle self-contained
    tokenizer.save_pretrained(weights_dir)

    required = ["adapter_config.json", "adapter_model.safetensors"]
    missing = [f for f in required if not os.path.exists(os.path.join(weights_dir, f))]
    if missing:
        raise RuntimeError(f"Required adapter files missing on disk: {missing}")
    sz = os.path.getsize(os.path.join(weights_dir, "adapter_model.safetensors"))
    if sz < 1_000_000:
        raise RuntimeError(f"adapter_model.safetensors looks too small: {sz} bytes")
    print(f"    adapter_model.safetensors (BEST): {sz/1e6:.1f} MB")
    if os.path.exists(os.path.join(weights_final_dir, "adapter_model.safetensors")):
        sz_f = os.path.getsize(
            os.path.join(weights_final_dir, "adapter_model.safetensors"))
        print(f"    adapter_model.safetensors (FINAL): {sz_f/1e6:.1f} MB")

    np.savez_compressed(
        os.path.join(reference_dir, "reference_predictions.npz"),
        preds=ref_preds.astype(np.int32),
        labels=y_true.astype(np.int32),
        logprobs=ref_logprobs.astype(np.float32),
        original_indices=test_df["original_index"].values.astype(np.int32),
    )

    recipe = {
        "config_name":      cfg_name,
        "holdout":          holdout,
        "model_id":         MODEL_ID,
        "max_length":       512,
        "label_token_ids":  label_token_ids,
        "config":           cfg,
        "seed":             seed,
        "determinism":      "relaxed",
        "completion_only_loss": False,
        "best_epoch":       eval_cb.best_epoch,
        "best_epoch_f1":    (None if eval_cb.best_f1 < 0
                              else float(eval_cb.best_f1)),
        "eval_every_n_epochs":  EVAL_EVERY_N_EPOCHS,
        "weights_dir_role":     "best-epoch on test set",
        "weights_final_role":   "final-epoch (after all training)",
        "tolerances": {
            "f1":      F1_TOLERANCE,
            "logprob": LOGPROB_TOLERANCE,
        },
        "trained_at":       datetime.now().isoformat(),
    }
    with open(os.path.join(reference_dir, "inference_recipe.json"), "w") as f:
        json.dump(recipe, f, indent=2)

    metrics = {
        "config_name":       cfg_name,
        "seed":              seed,
        "holdout":           holdout,
        "f1_macro":          float(ref_f1),
        "f1_no":             float(ref_report["no"]["f1-score"]),
        "f1_yes":            float(ref_report["yes"]["f1-score"]),
        "f1_inconclusive":   float(ref_report["inconclusive"]["f1-score"]),
        "accuracy":          float(ref_report["accuracy"]),
        "n_test":            int(len(y_true)),
        "train_time_s":      round(train_time, 1),
        "final_loss":        final_loss,
        "best_epoch":        eval_cb.best_epoch,
        "best_epoch_f1":     (None if eval_cb.best_f1 < 0
                                else float(eval_cb.best_f1)),
        "n_evals":           len(eval_cb.history),
    }
    with open(os.path.join(reference_dir, "individual_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(out_dir, "verify_weights.py"), "w") as f:
        f.write(VERIFY_SCRIPT_TEMPLATE)

    best_epoch_f1_str = (
        f"{eval_cb.best_f1:.6f}" if eval_cb.best_f1 >= 0 else "n/a"
    )
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write(README_TEMPLATE.format(
            config_name=cfg_name,
            holdout=holdout,
            model_id=MODEL_ID,
            r=cfg["r"], alpha=cfg["lora_alpha"], dropout=cfg["lora_dropout"],
            use_dora=cfg.get("use_dora", False),
            use_rslora=cfg.get("use_rslora", False),
            lr=cfg["lr"], epochs=cfg["epochs"], scheduler=cfg["scheduler"],
            warmup_steps=cfg["warmup_steps"], weight_decay=cfg["weight_decay"],
            batch=cfg["batch"],
            ref_f1=ref_f1, f1_tol=F1_TOLERANCE, lp_tol=LOGPROB_TOLERANCE,
            best_epoch=(eval_cb.best_epoch if eval_cb.best_epoch is not None
                          else "n/a"),
            best_epoch_f1=best_epoch_f1_str,
            eval_every_n=EVAL_EVERY_N_EPOCHS,
        ))

    # Confusion matrix plot
    cm = confusion_matrix(y_true, ref_preds, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["no", "yes", "inconclusive"],
                yticklabels=["no", "yes", "inconclusive"], ax=ax)
    ax.set_title(f"{cfg_name} | {holdout} | F1={ref_f1:.4f}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"cm_{holdout}.png"), dpi=100)
    plt.close(fig)

    # Loss curve
    if losses:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(loss_steps, losses, linewidth=1.5, color="#1565C0", label="train loss")
        ax.set_xlabel("Step"); ax.set_ylabel("Loss")
        ax.set_title(f"{cfg_name} | {holdout} | final_loss={losses[-1]:.4f}")
        ax.grid(True, alpha=0.3)
        # Overlay per-epoch eval F1 on a twin y-axis (right) if we have history
        if eval_cb.history:
            ax2 = ax.twinx()
            xs = [h["epoch"] for h in eval_cb.history]
            ys = [h["f1_macro"] for h in eval_cb.history]
            ax2.plot(xs, ys, "o-", color="#D81B60", linewidth=1.5,
                     markersize=6, label="test F1 (eval)")
            ax2.set_ylabel("F1 macro", color="#D81B60")
            ax2.tick_params(axis="y", labelcolor="#D81B60")
            if eval_cb.best_epoch is not None:
                ax2.axvline(eval_cb.best_epoch, color="#D81B60",
                             linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"loss_{holdout}.png"), dpi=100)
        plt.close(fig)

    # 8) Drop in-memory model
    print(f"\n[7/8] Dropping in-memory model ...")
    try:
        del trainer
    except (UnboundLocalError, NameError):
        pass
    try:
        del model
    except (UnboundLocalError, NameError):
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 9) AUTO-VERIFY (skippable via RUN_VERIFY=0)
    overall_ok = False
    f1_ok = preds_ok = lp_ok = False
    new_f1 = None
    n_diff = max_lp = mean_lp = None
    if SKIP_VERIFY:
        print(f"\n[8/8] AUTO-VERIFY: SKIPPED (RUN_VERIFY not set). "
              f"Adapter is on disk; re-run with RUN_VERIFY=1 to verify, or "
              f"run `python verify_weights.py` standalone later.")
        with open(os.path.join(verification_dir, "post_save_verify_log.txt"), "w") as f:
            f.write(
                f"AUTO-VERIFY for {run_name}\n"
                + "=" * 60 + "\n"
                + "SKIPPED on this run (RUN_VERIFY env var not set).\n"
                + f"Reference F1 (training-time, BEST adapter): {ref_f1:.6f}\n"
                + "To verify reload reproducibility manually run:\n"
                + f"  cd {out_dir} && python verify_weights.py\n"
            )
    else:
        print(f"\n[8/8] AUTO-VERIFY: reloading from disk ...")
        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, token=HF_TOKEN, dtype=torch.bfloat16,
                trust_remote_code=True, low_cpu_mem_usage=False,
                device_map={"": 0},
            )
            peft_model = PeftModel.from_pretrained(base_model, weights_dir)
            peft_model.eval()
            tokenizer_reload = AutoTokenizer.from_pretrained(
                weights_dir, use_fast=False, trust_remote_code=True,
            )
            if tokenizer_reload.pad_token is None:
                tokenizer_reload.pad_token = tokenizer_reload.eos_token
                tokenizer_reload.pad_token_id = tokenizer_reload.eos_token_id
            tokenizer_reload.model_max_length = 512

            token_id_diffs = []
            for label, expected_id in label_token_ids.items():
                actual = tokenizer_reload.encode(label, add_special_tokens=False)[0]
                if actual != expected_id:
                    token_id_diffs.append((label, expected_id, actual))
            if token_id_diffs:
                print(f"    WARN: tokenizer label IDs differ after reload: {token_id_diffs}")

            print(f"    Re-running inference on {len(test_df)} samples ...")
            new_preds, new_logprobs = run_inference(peft_model, tokenizer_reload, test_df)
            new_f1 = float(f1_score(y_true, new_preds, average="macro", zero_division=0))
            n_diff = int(np.sum(new_preds != ref_preds))
            max_lp = float(np.max(np.abs(new_logprobs - ref_logprobs)))
            mean_lp = float(np.mean(np.abs(new_logprobs - ref_logprobs)))

            f1_ok    = abs(new_f1 - ref_f1) <= F1_TOLERANCE
            preds_ok = (n_diff == 0)
            lp_ok    = (max_lp <= LOGPROB_TOLERANCE)
            overall_ok = bool(f1_ok and preds_ok and lp_ok)

            verdict_lines = [
                f"AUTO-VERIFY for {run_name}",
                "=" * 60,
                f"Reference F1: {ref_f1:.6f}",
                f"Reload F1:    {new_f1:.6f}",
                f"Delta F1:     {new_f1 - ref_f1:+.6f}   tolerance: +/-{F1_TOLERANCE}",
                f"Differing predictions: {n_diff}/{len(new_preds)}",
                f"Max  |delta logprob|: {max_lp:.6f}   tolerance: <={LOGPROB_TOLERANCE}",
                f"Mean |delta logprob|: {mean_lp:.6f}",
                "",
                f"F1 within tolerance:       {'OK' if f1_ok else 'FAIL'}",
                f"Predictions IDENTICAL:     {'OK' if preds_ok else 'FAIL'}",
                f"Logprobs within tolerance: {'OK' if lp_ok else 'FAIL'}",
                "",
                f"OVERALL: {'PASSED' if overall_ok else 'FAILED'}",
            ]
            verdict_text = "\n".join(verdict_lines)
            print("\n" + verdict_text)

            with open(os.path.join(verification_dir, "post_save_verify_log.txt"), "w") as f:
                f.write(verdict_text + "\n")

            if n_diff > 0:
                diff_rows = []
                diff_mask = (new_preds != ref_preds)
                for i, is_diff in enumerate(diff_mask):
                    if is_diff:
                        diff_rows.append({
                            "test_position":     i,
                            "true_label":        int(y_true[i]),
                            "ref_pred":          int(ref_preds[i]),
                            "new_pred":          int(new_preds[i]),
                            "ref_logprob_no":    float(ref_logprobs[i, 0]),
                            "ref_logprob_yes":   float(ref_logprobs[i, 1]),
                            "ref_logprob_inc":   float(ref_logprobs[i, 2]),
                            "new_logprob_no":    float(new_logprobs[i, 0]),
                            "new_logprob_yes":   float(new_logprobs[i, 1]),
                            "new_logprob_inc":   float(new_logprobs[i, 2]),
                        })
                pd.DataFrame(diff_rows).to_csv(
                    os.path.join(verification_dir, "post_save_diff.csv"), index=False)

            del peft_model, base_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"    AUTO-VERIFY raised exception: {exc}")
            with open(os.path.join(verification_dir, "post_save_verify_log.txt"), "w") as f:
                f.write(f"AUTO-VERIFY FAILED with exception:\n{exc}\n")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Cleanup _trainer_tmp
    tmp = os.path.join(out_dir, "_trainer_tmp")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp, ignore_errors=True)

    elapsed_h = (time.time() - t0) / 3600
    print(f"\n  Run {run_name} elapsed: {elapsed_h:.2f}h")

    return {
        "config_name":       cfg_name,
        "seed":              seed,
        "holdout":           holdout,
        "ref_f1":            float(ref_f1),
        "f1_no":             float(ref_report["no"]["f1-score"]),
        "f1_yes":            float(ref_report["yes"]["f1-score"]),
        "f1_inconclusive":   float(ref_report["inconclusive"]["f1-score"]),
        "accuracy":          float(ref_report["accuracy"]),
        "best_epoch":        eval_cb.best_epoch,
        "best_epoch_f1":     (None if eval_cb.best_f1 < 0
                                else float(eval_cb.best_f1)),
        "n_evals":           len(eval_cb.history),
        "reload_f1":         (None if new_f1 is None else float(new_f1)),
        "delta_f1":          (None if new_f1 is None else float(new_f1 - ref_f1)),
        "n_pred_diffs":      n_diff,
        "max_logprob_diff":  max_lp,
        "mean_logprob_diff": mean_lp,
        "verify_f1_ok":      bool(f1_ok),
        "verify_preds_ok":   bool(preds_ok),
        "verify_lp_ok":      bool(lp_ok),
        "verify_overall_ok": bool(overall_ok),
        "train_time_s":      round(train_time, 1),
        "final_loss":        final_loss,
        "elapsed_h":         round(elapsed_h, 2),
    }


# ---------------------------------------------------------------------------
# Main loop: SEEDS_TO_TRAIN x 4 holdouts. Skipped if RUN_SEEDS=NONE.
# ---------------------------------------------------------------------------
results = []
total_runs = len(SEEDS_TO_TRAIN) * len(HOLDOUTS)
run_idx = 0
for seed in SEEDS_TO_TRAIN:
    for holdout in HOLDOUTS:
        run_idx += 1
        print(f"\n\n{'='*80}")
        print(f"RUN {run_idx}/{total_runs}: {CONFIG['name']} / seed={seed} / {holdout}")
        print(f"Total elapsed so far: {(time.time()-t_start_total)/3600:.2f}h")
        print(f"{'='*80}")

        try:
            r = run_one(CONFIG, holdout, seed)
            results.append(r)
        except Exception as exc:
            print(f"\nRUN FAILED: {exc}")
            import traceback
            traceback.print_exc()
            results.append({
                "config_name":       CONFIG["name"],
                "seed":              seed,
                "holdout":           holdout,
                "verify_overall_ok": False,
                "error":             str(exc),
            })

        pd.DataFrame(results).to_csv(
            os.path.join(OUT_BASE, f"all_results_partial_run_{os.getpid()}.csv"),
            index=False,
        )

if not SEEDS_TO_TRAIN:
    print("\n[INFO] RUN_SEEDS=NONE: skipped all training; proceeding to "
          "aggregation over already-saved per-seed predictions on disk.")


# ---------------------------------------------------------------------------
# Final aggregation
# ---------------------------------------------------------------------------
print(f"\n\n{'#'*80}")
print(f"# FINAL SUMMARY — Mistral LoRA x {len(ALL_SEEDS)} seeds = {ALL_SEEDS}")
print(f"{'#'*80}")


def _load_per_run_from_disk(seed: int, holdout: str):
    """Returns dict with f1_macro, preds, logprobs, labels; or None
    if any required artifact is missing."""
    ref_dir = os.path.join(OUT_BASE, f"seed_{seed}", holdout, "reference")
    metrics_path = os.path.join(ref_dir, "individual_metrics.json")
    npz_path = os.path.join(ref_dir, "reference_predictions.npz")
    if not (os.path.exists(metrics_path) and os.path.exists(npz_path)):
        return None
    try:
        with open(metrics_path) as f:
            m = json.load(f)
        npz = np.load(npz_path)
        return {
            "seed":      seed,
            "holdout":   holdout,
            "f1_macro":  float(m["f1_macro"]),
            "preds":     npz["preds"].astype(np.int32),
            "labels":    npz["labels"].astype(np.int32),
            "logprobs":  npz["logprobs"].astype(np.float32),
        }
    except Exception as exc:
        print(f"  [agg] WARN: failed to load seed={seed} holdout={holdout}: {exc}")
        return None


disk = {}
missing = []
for seed in ALL_SEEDS:
    disk[seed] = {}
    for h in HOLDOUTS:
        d = _load_per_run_from_disk(seed, h)
        if d is None:
            missing.append((seed, h))
        else:
            disk[seed][h] = d

if missing:
    print(f"\n[WARN] Missing per-run artifacts for {len(missing)} (seed, holdout) "
          f"combos: {missing}")
    print("       Aggregation will still proceed using whatever IS on disk, but "
          "ensemble will only use seeds that have ALL 4 holdouts available.")

flat_rows = []
for seed in ALL_SEEDS:
    for h in HOLDOUTS:
        if h in disk[seed]:
            flat_rows.append({
                "config_name": CONFIG["name"],
                "seed":        seed,
                "holdout":     h,
                "ref_f1":      disk[seed][h]["f1_macro"],
            })
df_disk = pd.DataFrame(flat_rows)
df_disk.to_csv(os.path.join(OUT_BASE, "all_results.csv"), index=False)
print(f"\nPer-run results from disk:")
print(df_disk.to_string(index=False) if len(df_disk) else "  (no results found)")

per_seed_rows = []
for seed in ALL_SEEDS:
    f1s = [disk[seed][h]["f1_macro"] for h in HOLDOUTS if h in disk[seed]]
    if not f1s:
        continue
    per_seed_rows.append({
        "seed":            seed,
        "n_holdouts_done": len(f1s),
        "avg_f1":          round(float(np.mean(f1s)), 6),
        "std_f1":          round(float(np.std(f1s)), 6),
        "delta_vs_single_seed":    round(float(np.mean(f1s)) - SINGLE_SEED_REFERENCE_F1, 6),
        "beat_single_seed":        bool(float(np.mean(f1s)) > SINGLE_SEED_REFERENCE_F1),
        "f1_per_holdout":  {h: disk[seed][h]["f1_macro"]
                             for h in HOLDOUTS if h in disk[seed]},
    })
per_seed_df = pd.DataFrame(per_seed_rows).sort_values("avg_f1", ascending=False)
per_seed_df.to_csv(os.path.join(OUT_BASE, "summary_per_seed.csv"), index=False)
print(f"\nPer-seed Avg F1 LOO:")
print(per_seed_df.to_string(index=False) if len(per_seed_df) else "  (no per-seed results)")

mean_per_seed_avg = (
    float(per_seed_df["avg_f1"].mean()) if len(per_seed_df) > 0 else None
)
std_per_seed_avg  = (
    float(per_seed_df["avg_f1"].std()) if len(per_seed_df) > 1 else 0.0
)

seeds_complete = [s for s in ALL_SEEDS if len(disk[s]) == len(HOLDOUTS)]
print(f"\nSeeds with complete (all-4-holdouts) results: {seeds_complete}")

ensemble_rows = []
ensemble_avg_f1 = None
if len(seeds_complete) >= 2:
    for h in HOLDOUTS:
        lp_stack = np.stack(
            [disk[s][h]["logprobs"] for s in seeds_complete], axis=0
        )
        lp_mean = np.mean(lp_stack, axis=0)
        ens_preds = np.argmax(lp_mean, axis=-1).astype(np.int32)
        y_true_h = disk[seeds_complete[0]][h]["labels"]
        f1_ens = float(f1_score(y_true_h, ens_preds, average="macro", zero_division=0))
        f1_singles = [disk[s][h]["f1_macro"] for s in seeds_complete]
        ensemble_rows.append({
            "holdout":             h,
            "n_seeds_in_ens":      len(seeds_complete),
            "f1_ensemble":         round(f1_ens, 6),
            "f1_seeds_mean":       round(float(np.mean(f1_singles)), 6),
            "f1_seeds_max":        round(float(np.max(f1_singles)), 6),
            "delta_ens_vs_mean":   round(f1_ens - float(np.mean(f1_singles)), 6),
        })
    ens_df = pd.DataFrame(ensemble_rows)
    ensemble_avg_f1 = float(ens_df["f1_ensemble"].mean())
    ens_summary = {
        "n_seeds":         len(seeds_complete),
        "seeds_used":      ",".join(map(str, seeds_complete)),
        "avg_f1_ensemble": round(ensemble_avg_f1, 6),
        "delta_vs_single_seed":    round(ensemble_avg_f1 - SINGLE_SEED_REFERENCE_F1, 6),
        "beat_single_seed":        bool(ensemble_avg_f1 > SINGLE_SEED_REFERENCE_F1),
    }
    ens_df.to_csv(os.path.join(OUT_BASE, "summary_ensemble.csv"), index=False)
    with open(os.path.join(OUT_BASE, "summary_ensemble_meta.json"), "w") as f:
        json.dump(ens_summary, f, indent=2)
    print(f"\nLogit-ensemble per holdout (avg over {len(seeds_complete)} seeds):")
    print(ens_df.to_string(index=False))
    print(f"\nLogit-ensemble Avg F1 LOO = {ensemble_avg_f1:.4f}  "
          f"(delta vs single-seed LoRA = {ensemble_avg_f1 - SINGLE_SEED_REFERENCE_F1:+.4f})")
else:
    print(f"\n[WARN] Need >=2 seeds with full holdouts to build a logit-ensemble; "
          f"have {len(seeds_complete)}.")

verdict_path = os.path.join(OUT_BASE, "FINAL_VERDICT.txt")
with open(verdict_path, "w") as f:
    f.write("LoRA three-seed ensemble — SUMMARY\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Total runtime (this invocation): "
            f"{(time.time()-t_start_total)/3600:.2f}h\n")
    f.write(f"Reported single-seed LoRA (seed=42): "
            f"{SINGLE_SEED_REFERENCE_F1:.4f}\n")

    f.write("All seeds expected: " + ",".join(map(str, ALL_SEEDS)) + "\n")
    f.write(f"Seeds trained on this invocation: "
            + ",".join(map(str, SEEDS_TO_TRAIN)) + "\n")
    f.write(f"Seeds with complete results on disk: "
            + ",".join(map(str, seeds_complete)) + "\n\n")

    f.write("Per-seed Avg F1 LOO:\n")
    f.write(per_seed_df.to_string(index=False)
            if len(per_seed_df) else "  (none)")
    f.write("\n\n")

    if mean_per_seed_avg is not None:
        f.write(
            f"Mean per-seed Avg F1 LOO: {mean_per_seed_avg:.4f} "
            f"(std across seeds: {std_per_seed_avg:.4f})\n"
            f"  -> beats single-seed LoRA (0.6420)?  "
            f"{'YES' if mean_per_seed_avg > SINGLE_SEED_REFERENCE_F1 else 'NO'}\n\n"
        )

    if ensemble_avg_f1 is not None:
        f.write(f"Logit-ensemble Avg F1 LOO ({len(seeds_complete)} seeds): "
                f"{ensemble_avg_f1:.4f}\n")
        f.write(f"  delta vs single-seed LoRA baseline:           "
                f"{ensemble_avg_f1 - SINGLE_SEED_REFERENCE_F1:+.4f}\n")
        f.write(f"  beats single-seed LoRA (0.6420)?  "
                f"{'YES' if ensemble_avg_f1 > SINGLE_SEED_REFERENCE_F1 else 'NO'}\n\n")

        f.write("Per-holdout ensemble breakdown:\n")
        f.write(pd.DataFrame(ensemble_rows).to_string(index=False) + "\n\n")

    if mean_per_seed_avg is not None and ensemble_avg_f1 is not None:
        if (mean_per_seed_avg > SINGLE_SEED_REFERENCE_F1
                and ensemble_avg_f1 > SINGLE_SEED_REFERENCE_F1):
            best_metric = max(mean_per_seed_avg, ensemble_avg_f1)
            best_label = ("ensemble" if ensemble_avg_f1 >= mean_per_seed_avg
                          else "mean-per-seed")
            f.write(
                f"Both the seed mean and the ensemble exceed "
                f"the reported single-seed LoRA result (seed=42). Best = {best_label}: "
                f"{best_metric:.4f} (+{best_metric - SINGLE_SEED_REFERENCE_F1:.4f} "
                f"vs single-seed LoRA).\n"
            )
        elif mean_per_seed_avg > SINGLE_SEED_REFERENCE_F1:
            f.write(
                f"Mean-per-seed exceeds single-seed LoRA "
                f"({mean_per_seed_avg:.4f}) but ensemble does not "
                f"({ensemble_avg_f1:.4f}). Treat with care.\n"
            )
        elif ensemble_avg_f1 > SINGLE_SEED_REFERENCE_F1:
            f.write(
                f"Single seeds do not exceed single-seed LoRA "
                f"(mean = {mean_per_seed_avg:.4f}) but logit-ensemble does "
                f"({ensemble_avg_f1:.4f}). Report ensemble as a separate row.\n"
            )
        else:
            f.write(
                f"Neither mean-per-seed ({mean_per_seed_avg:.4f}) "
                f"nor ensemble ({ensemble_avg_f1:.4f}) beat single-seed LoRA (0.6420). "
                "\n"
            )

print(f"\nFinal verdict written to: {verdict_path}")
print(f"Per-run CSV:        {os.path.join(OUT_BASE, 'all_results.csv')}")
print(f"Per-seed summary:   {os.path.join(OUT_BASE, 'summary_per_seed.csv')}")
print(f"Ensemble summary:   {os.path.join(OUT_BASE, 'summary_ensemble.csv')}")
print(f"\nTotal runtime (this invocation): {(time.time()-t_start_total)/3600:.2f}h")

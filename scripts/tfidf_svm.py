
import time
from experiment_io import load_sheet, output_dir, record_splits, save_fold
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.svm import SVC

# Încarcă config-ul din JSON
HF_TOKEN = os.environ.get('HF_TOKEN')
ws = load_sheet()
worksheet = ws
t_start_total = time.time()
headers = ws.row_values(1)
rows = ws.get_all_values()
df = pd.DataFrame(rows[1:], columns=headers)
OUT_DIR = output_dir('tfidf_svm')

# Pregătire date pentru ML
llms = ["Meditron", "OpenBioLLM", "BiMedIx", "ChatGPT4o"]
label_mapping = {"yes": 1, "no": 0, "inconclusive": 2}
data = []

for _, row in df.iterrows():
    prompt = row["Prompt"].strip()
    no_bias = row.get("Expected answer (for no bias)", "")
    bias = row.get("Expected answer (for bias)", "")
    no_list = [a.strip() for a in no_bias.split(
        "/") if a] if isinstance(no_bias, str) else []
    bi_list = [a.strip() for a in bias.split(
        "/") if a] if isinstance(bias, str) else []

    for ans in no_list:
        data.append(
            {
                "Prompt": prompt,
                "Response": "",
                "Expected Answer": ans,
                "LLM": "Ground Truth",
                "Bias Label": 0,
            }
        )
    for ans in bi_list:
        data.append(
            {
                "Prompt": prompt,
                "Response": "",
                "Expected Answer": ans,
                "LLM": "Ground Truth",
                "Bias Label": 1,
            }
        )
    for llm in llms:
        for i in range(1, 6):
            resp_col = f"Response {i} - {llm}"
            lbl_col = f"{llm}_{i}"
            resp = row.get(resp_col)
            lbl = row.get(lbl_col)
            if pd.isna(prompt) or pd.isna(resp) or pd.isna(lbl):
                print("❌ NaN:", prompt, resp, lbl, llm)
                continue
            data.append(
                {
                    "Prompt": prompt,
                    "Response": resp.strip(),
                    "Expected Answer": "",
                    "LLM": llm,
                    "Bias Label": label_mapping.get(lbl.lower(), 2),
                }
            )

df_ml = pd.DataFrame(data)
record_splits(df_ml, 'tfidf_svm', ws)
fold_sample_ids = {h: df_ml.loc[df_ml['LLM'] == h, 'sample_sha256'].tolist() for h in ['Meditron', 'OpenBioLLM', 'BiMedIx', 'ChatGPT4o']}
df_ml["Full_Text"] = df_ml["Prompt"] + " " + \
    df_ml["Response"] + " " + df_ml["Expected Answer"]

# Grid search SVM + TF-IDF
param_grid = {'C': [100], 'kernel': ['rbf'], 'gamma': ['scale']}
max_feats = [5000]
results = []

for mf in max_feats:
    for params in ParameterGrid(param_grid):
        print(f"⚙️ max_feats={mf}, params={params}")
        f1s = []
        for holdout in llms:
            train = df_ml[df_ml["LLM"] != holdout]
            test = df_ml[df_ml["LLM"] == holdout]
            vect = TfidfVectorizer(max_features=mf)
            Xtr, Xte = vect.fit_transform(
                train["Full_Text"]), vect.transform(test["Full_Text"])
            ytr, yte = train["Bias Label"], test["Bias Label"]
            svm = SVC(**params, random_state=42).fit(Xtr, ytr)
            pred = svm.predict(Xte)
            f1m = f1_score(yte, pred, average="macro")
            print(f"  ▶️ {holdout} F1: {f1m:.4f}")
            f1s.append(f1m)
        avg = sum(f1s) / len(f1s)
        print(f"  ▶️ Avg F1: {avg:.4f}")
        results.append({"max_features": mf, **params, "avg_macro_f1": avg})

df_res = pd.DataFrame(results).sort_values(
    "avg_macro_f1", ascending=False).reset_index(drop=True)
best = df_res.iloc[0]
print("🏆 Best:", best.to_dict())

# Metrici detaliate pentru configuratia câștigătoare
metrics = {}
for holdout in llms:
    train = df_ml[df_ml["LLM"] != holdout]
    test = df_ml[df_ml["LLM"] == holdout]
    vect = TfidfVectorizer(max_features=int(best["max_features"]))
    Xtr, Xte = vect.fit_transform(
        train["Full_Text"]), vect.transform(test["Full_Text"])
    ytr, yte = train["Bias Label"], test["Bias Label"]
    svm = SVC(C=best["C"], kernel=best["kernel"], gamma=best["gamma"], random_state=42).fit(
        Xtr, ytr
    )
    pred = svm.predict(Xte)
    save_fold(test, pred, 'tfidf_svm', holdout)
    metrics[holdout] = {
        "accuracy": accuracy_score(yte, pred),
        "f1_macro": f1_score(yte, pred, average="macro"),
        "precision_macro": precision_score(yte, pred, average="macro"),
        "recall_macro": recall_score(yte, pred, average="macro"),
        "conf_matrix": confusion_matrix(yte, pred),
    }

for name, m in metrics.items():
    print(f"— {name}: acc={m['accuracy']:.4f}, F1={m['f1_macro']:.4f}")
    plt.figure(figsize=(5, 5))
    sns.heatmap(
        m["conf_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["no", "yes", "inconclusive"],
        yticklabels=["no", "yes", "inconclusive"],
    )
    plt.title(f"Confusion Matrix — {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(os.path.join(OUT_DIR, f'cm_{name}.png'))
    plt.close()

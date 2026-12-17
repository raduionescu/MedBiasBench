
import time
from experiment_io import load_sheet, output_dir, record_splits, save_fold
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import ParameterGrid

# Încarcă config-ul din JSON
HF_TOKEN = os.environ.get('HF_TOKEN')
ws = load_sheet()
worksheet = ws
t_start_total = time.time()
headers = ws.row_values(1)
rows = ws.get_all_values()
df = pd.DataFrame(rows[1:], columns=headers)
OUT_DIR = output_dir('tfidf_rf')

# Pregătire date pentru ML
llms = ["Meditron", "OpenBioLLM", "BiMedIx", "ChatGPT4o"]
label_mapping = {"yes": 1, "no": 0, "inconclusive": 2}
data = []

for _, row in df.iterrows():
    prompt = row["Prompt"].strip()
    no_bias = row.get("Expected answer (for no bias)", "")
    bias = row.get("Expected answer (for bias)", "")
    no_list = (
        [a.strip() for a in no_bias.split("/") if a]
        if isinstance(no_bias, str)
        else []
    )
    bi_list = (
        [a.strip() for a in bias.split("/") if a]
        if isinstance(bias, str)
        else []
    )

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
record_splits(df_ml, 'tfidf_rf', ws)
fold_sample_ids = {h: df_ml.loc[df_ml['LLM'] == h, 'sample_sha256'].tolist() for h in ['Meditron', 'OpenBioLLM', 'BiMedIx', 'ChatGPT4o']}
df_ml["Full_Text"] = (
    df_ml["Prompt"] + " " + df_ml["Response"] + " " + df_ml["Expected Answer"]
)

# Hyperparameter grid pentru RandomForest + TF-IDF
param_grid_rf = {'n_estimators': [50], 'max_depth': [None], 'min_samples_split': [2], 'min_samples_leaf': [1]}
max_features_options = [5000]
results_rf = []

for max_features in max_features_options:
    for params in ParameterGrid(param_grid_rf):
        print(f"\n🔹 Config: max_features={max_features}, params={params}")
        f1_list = []

        for llm_out in llms:
            train_data = df_ml[df_ml["LLM"] != llm_out]
            test_data = df_ml[df_ml["LLM"] == llm_out]

            vect = TfidfVectorizer(max_features=max_features)
            X_train = vect.fit_transform(train_data["Full_Text"])
            X_test = vect.transform(test_data["Full_Text"])
            y_test = test_data["Bias Label"]

            model = RandomForestClassifier(
                n_estimators=params["n_estimators"],
                max_depth=params["max_depth"],
                min_samples_split=params["min_samples_split"],
                min_samples_leaf=params["min_samples_leaf"],
                random_state=42,
            )
            model.fit(X_train, train_data["Bias Label"])

            y_pred = model.predict(X_test)
            f1_mac = f1_score(y_test, y_pred, average="macro")
            print(f"  ▶️ {llm_out} F1 Macro: {f1_mac:.4f}")
            f1_list.append(f1_mac)

        avg_f1 = sum(f1_list) / len(f1_list)
        print(f"  ▶️ Average F1 Macro across all LLMs: {avg_f1:.4f}")

        results_rf.append(
            {
                "max_features": max_features,
                **params,
                "avg_macro_f1": avg_f1,
            }
        )

# Selectează cea mai bună configurație
df_rf = (
    pd.DataFrame(results_rf)
    .sort_values("avg_macro_f1", ascending=False)
    .reset_index(drop=True)
)
best_cfg = df_rf.iloc[0]

best_max_feats = int(best_cfg["max_features"])
best_n_estim = int(best_cfg["n_estimators"])
raw_max_depth = best_cfg["max_depth"]
best_max_depth = None if pd.isna(raw_max_depth) else int(raw_max_depth)
best_min_split = int(best_cfg["min_samples_split"])
best_min_leaf = int(best_cfg["min_samples_leaf"])

print("\n🔹 Best RandomForest configuration:")
print(f"   max_features      = {best_max_feats}")
print(f"   n_estimators      = {best_n_estim}")
print(f"   max_depth         = {best_max_depth}")
print(f"   min_samples_split = {best_min_split}")
print(f"   min_samples_leaf  = {best_min_leaf}")
print(f"   avg_macro_f1      = {best_cfg['avg_macro_f1']:.4f}")

# Detalii metrice pentru fiecare LLM
print("\n🔹 Detailed metrics for best RandomForest config:")
for llm_out in llms:
    train_data = df_ml[df_ml["LLM"] != llm_out]
    test_data = df_ml[df_ml["LLM"] == llm_out]

    vect = TfidfVectorizer(max_features=best_max_feats)
    X_train = vect.fit_transform(train_data["Full_Text"])
    X_test = vect.transform(test_data["Full_Text"])
    y_test = test_data["Bias Label"]

    model = RandomForestClassifier(
        n_estimators=best_n_estim,
        max_depth=best_max_depth,
        min_samples_split=best_min_split,
        min_samples_leaf=best_min_leaf,
        random_state=42,
    )
    model.fit(X_train, train_data["Bias Label"])
    y_pred = model.predict(X_test)

    save_fold(test_data, y_pred, 'tfidf_rf', llm_out)
    acc = accuracy_score(y_test, y_pred)
    f1_mac = f1_score(y_test, y_pred, average="macro")
    prec_mac = precision_score(y_test, y_pred, average="macro")
    rec_mac = recall_score(y_test, y_pred, average="macro")
    cm = confusion_matrix(y_test, y_pred)

    print(
        f"  • {llm_out}: acc={acc:.4f}, "
        f"F1_macro={f1_mac:.4f}, "
        f"prec_macro={prec_mac:.4f}, "
        f"recall_macro={rec_mac:.4f}"
    )

    plt.figure(figsize=(5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["no", "yes", "inconclusive"],
        yticklabels=["no", "yes", "inconclusive"],
    )
    plt.title(f"Confusion Matrix — hold-out {llm_out}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(os.path.join(OUT_DIR, f'cm_{llm_out}.png'))
    plt.close()

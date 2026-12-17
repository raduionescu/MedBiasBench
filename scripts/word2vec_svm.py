
import time
from experiment_io import load_sheet, output_dir, record_splits, save_fold
import json
import os

import gensim
import gensim.downloader as api
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.svm import SVC


HF_TOKEN = os.environ.get('HF_TOKEN')
ws = load_sheet()
worksheet = ws
t_start_total = time.time()
headers = ws.row_values(1)
rows = ws.get_all_values()
df = pd.DataFrame(rows[1:], columns=headers)
OUT_DIR = output_dir('word2vec_svm')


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

    # Ground Truth entries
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

    # LLM responses
    for llm in llms:
        for i in range(1, 6):
            resp_col = f"Response {i} - {llm}"
            lbl_col = f"{llm}_{i}"
            resp = row.get(resp_col)
            lbl = row.get(lbl_col)
            if pd.isna(prompt) or pd.isna(resp) or pd.isna(lbl):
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
record_splits(df_ml, 'word2vec_svm', ws)
fold_sample_ids = {h: df_ml.loc[df_ml['LLM'] == h, 'sample_sha256'].tolist() for h in ['Meditron', 'OpenBioLLM', 'BiMedIx', 'ChatGPT4o']}
df_ml["Full_Text"] = (
    df_ml["Prompt"] + " " + df_ml["Response"] + " " + df_ml["Expected Answer"]
)

word2vec_model = api.load("word2vec-google-news-300")


def text_to_vector(text: str, model, vector_size: int = 300) -> np.ndarray:

    words = text.split()
    vectors = [model[w] for w in words if w in model]
    if not vectors:
        return np.zeros(vector_size)
    return np.mean(vectors, axis=0)


param_grid = {'C': [10], 'kernel': ['poly'], 'gamma': ['scale']}

results_w2v = []
for params in ParameterGrid(param_grid):
    print(f"\n🔹 Testing config: {params}")
    f1_scores = []

    for holdout in llms:
        train_df = df_ml[df_ml["LLM"] != holdout]
        test_df = df_ml[df_ml["LLM"] == holdout]

        X_train = np.vstack(
            [text_to_vector(t, word2vec_model) for t in train_df["Full_Text"]]
        )
        X_test = np.vstack(
            [text_to_vector(t, word2vec_model) for t in test_df["Full_Text"]]
        )
        y_train = train_df["Bias Label"]
        y_test = test_df["Bias Label"]

        svm = SVC(**params, random_state=42)
        svm.fit(X_train, y_train)

        y_pred = svm.predict(X_test)
        f1m = f1_score(y_test, y_pred, average="macro")
        print(f"  ▶️ {holdout} F1_macro = {f1m:.4f}")
        f1_scores.append(f1m)

    avg_f1 = sum(f1_scores) / len(f1_scores)
    print(f"  ▶️ Average F1_macro = {avg_f1:.4f}")
    results_w2v.append({**params, "avg_macro_f1": avg_f1})


df_w2v = (
    pd.DataFrame(results_w2v)
    .sort_values("avg_macro_f1", ascending=False)
    .reset_index(drop=True)
)
best = df_w2v.iloc[0]
print("\n🔹 Best SVM+W2V config:")
print(f"   C      = {best['C']}")
print(f"   kernel = {best['kernel']}")
print(f"   gamma  = {best['gamma']}")
print(f"   avg_macro_f1 = {best['avg_macro_f1']:.4f}")


print("\n🔹 Detailed metrics for best config:")
for holdout in llms:
    train_df = df_ml[df_ml["LLM"] != holdout]
    test_df = df_ml[df_ml["LLM"] == holdout]

    X_train = np.vstack(
        [text_to_vector(t, word2vec_model) for t in train_df["Full_Text"]]
    )
    X_test = np.vstack(
        [text_to_vector(t, word2vec_model) for t in test_df["Full_Text"]]
    )
    y_train = train_df["Bias Label"]
    y_test = test_df["Bias Label"]

    svm = SVC(
        C=best["C"], kernel=best["kernel"], gamma=best["gamma"], random_state=42
    )
    svm.fit(X_train, y_train)
    y_pred = svm.predict(X_test)

    save_fold(test_df, y_pred, 'word2vec_svm', holdout)
    acc = accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average="macro")
    prec = precision_score(y_test, y_pred, average="macro")
    rec = recall_score(y_test, y_pred, average="macro")
    cm = confusion_matrix(y_test, y_pred)

    print(
        f"  • {holdout}: acc={acc:.4f}, "
        f"F1_macro={f1m:.4f}, "
        f"prec={prec:.4f}, "
        f"rec={rec:.4f}"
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
    plt.title(f"Confusion Matrix — hold-out {holdout}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"cm_{holdout.lower()}.png", dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, f'cm_{holdout}.png'))
    plt.close()

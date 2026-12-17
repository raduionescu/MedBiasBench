"""Logistic-regression stacking of DeBERTa, in-context learning, and LoRA."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler

from experiment_io import LLMS, output_dir

LABEL_NAMES = ["no", "yes", "inconclusive"]
TEMPLATES = {
    "bert": "pred_ensemble_prob_avg_{holdout}.csv",
    "icl": "pred_qwen_minilm_k15_logprob_{holdout}.csv",
    "lora": "pred_mistral_lora_r64_lr3e5_ep10_{holdout}.csv",
}


def read_predictions(path):
    frame = pd.read_csv(path)
    required = {"index", "sample_sha256", "true_label", "pred_label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path}: required columns are {sorted(required)}.")
    if len(frame) != 1305:
        raise ValueError(f"{path}: expected all 1305 predictions, got {len(frame)}.")
    for column in ["index", "true_label", "pred_label"]:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{path}: {column} contains missing or non-integer values.")
        frame[column] = values.astype(int)
    if set(frame["index"]) != set(range(1305)):
        raise ValueError(f"{path}: duplicate or missing test indices.")
    for column in ["true_label", "pred_label"]:
        if not frame[column].isin([0, 1, 2]).all():
            raise ValueError(f"{path}: invalid three-class labels in {column}.")
    if not frame["sample_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all():
        raise ValueError(f"{path}: invalid or missing sample identities.")
    return frame.sort_values("index").reset_index(drop=True)


def softmax(values):
    values = values - values.max(axis=1, keepdims=True)
    exponentials = np.exp(values)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def load_fold(directories, holdout):
    frames = {
        name: read_predictions(path / TEMPLATES[name].format(holdout=holdout))
        for name, path in directories.items()
    }
    bert = frames["bert"]
    for name in ["icl", "lora"]:
        other = frames[name]
        for column in ["index", "sample_sha256", "true_label"]:
            if not np.array_equal(bert[column].to_numpy(), other[column].to_numpy()):
                raise ValueError(f"{holdout}: {name} and BERT have mismatched {column}.")
    bert_probs = bert[["prob_no", "prob_yes", "prob_inconclusive"]].to_numpy(dtype=float)
    if (
        not np.isfinite(bert_probs).all()
        or (bert_probs < 0).any()
        or (bert_probs > 1).any()
        or not np.allclose(bert_probs.sum(axis=1), 1.0, atol=0.0003, rtol=0)
    ):
        raise ValueError(f"{holdout}: invalid BERT probabilities.")
    logprobs = frames["icl"][["logprob_no", "logprob_yes", "logprob_inc"]].to_numpy(dtype=float)
    if not np.isfinite(logprobs).all() or (logprobs <= -999).any():
        raise ValueError(f"{holdout}: missing/invalid ICL log-probabilities.")
    lora_probs = np.eye(3)[frames["lora"]["pred_label"].to_numpy()]
    features = np.concatenate([bert_probs, softmax(logprobs), lora_probs], axis=1)
    return features, bert["true_label"].to_numpy(), bert["sample_sha256"].to_numpy()


def run(directories, destination):
    folds = {holdout: load_fold(directories, holdout) for holdout in LLMS}
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    pred_dir = destination / "predictions"
    pred_dir.mkdir(exist_ok=True)
    metrics = []
    for holdout in LLMS:
        training = [folds[name] for name in LLMS if name != holdout]
        x_train = np.concatenate([fold[0] for fold in training])
        y_train = np.concatenate([fold[1] for fold in training])
        if set(y_train) != {0, 1, 2}:
            raise ValueError(f"{holdout}: all three training classes are required.")
        x_test, y_test, identities = folds[holdout]
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
        classifier = LogisticRegression(
            max_iter=2000, solver="lbfgs", C=1.0, class_weight="balanced"
        )
        classifier.fit(x_train, y_train)
        if not np.isfinite(classifier.coef_).all() or not np.isfinite(classifier.intercept_).all():
            raise ValueError(f"{holdout}: the meta-learner produced non-finite coefficients.")
        predictions = classifier.predict(x_test)
        probabilities = classifier.predict_proba(x_test)
        if not np.isfinite(probabilities).all():
            raise ValueError(f"{holdout}: the meta-learner produced non-finite probabilities.")
        result = pd.DataFrame({
            "index": range(len(y_test)),
            "sample_sha256": identities,
            "true_label": y_test,
            "pred_label": predictions,
        })
        for position, label in enumerate(classifier.classes_):
            result[f"prob_{LABEL_NAMES[label]}"] = probabilities[:, position]
        result.to_csv(pred_dir / f"pred_meta_{holdout}.csv", index=False)
        report = classification_report(
            y_test, predictions, labels=[0, 1, 2],
            target_names=LABEL_NAMES, output_dict=True, zero_division=0,
        )
        (destination / f"report_{holdout}.json").write_text(json.dumps(report, indent=2) + "\n")
        metrics.append({
            "holdout": holdout,
            "f1_macro": f1_score(y_test, predictions, labels=[0, 1, 2], average="macro", zero_division=0),
            "accuracy": accuracy_score(y_test, predictions),
        })
    pd.DataFrame(metrics).to_csv(destination / "metrics.csv", index=False)
    recipe = {
        "configuration": "deberta_icl_lora_stacking_with_scaler",
        "feature_order": ["bert_prob_no/yes/inc", "icl_softmax_logprob_no/yes/inc", "lora_onehot_no/yes/inc"],
        "meta_learner": {"C": 1.0, "max_iter": 2000, "solver": "lbfgs", "class_weight": "balanced"},
        "avg_macro_f1": float(np.mean([row["f1_macro"] for row in metrics])),
        "inputs_sha256": {
            f"{name}/{holdout}": hashlib.sha256(
                (path / TEMPLATES[name].format(holdout=holdout)).read_bytes()
            ).hexdigest()
            for name, path in directories.items() for holdout in LLMS
        },
        "caveat": "Historical non-nested stacking; base-fold training may include the meta-test LLM.",
    }
    (destination / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    print(f"Average macro-F1: {recipe['avg_macro_f1']:.4f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in TEMPLATES:
        parser.add_argument(f"--{name}-dir", type=Path, required=True)
    args = parser.parse_args()
    run(
        {"bert": args.bert_dir, "icl": args.icl_dir, "lora": args.lora_dir},
        output_dir("stacking"),
    )


if __name__ == "__main__":
    main()

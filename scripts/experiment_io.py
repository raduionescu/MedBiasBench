"""Portable inputs and provenance for the selected historical experiments."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

LLMS = ["Meditron", "OpenBioLLM", "BiMedIx", "ChatGPT4o"]
LABELS = {"no": 0, "yes": 1, "inconclusive": 2}
ROOT = Path(__file__).resolve().parents[1]


class ResponsesSheet:
    """Expose the two sheet operations used by the historical scripts."""

    def __init__(self, rows):
        self.rows = rows

    def row_values(self, number):
        return self.rows[number - 1]

    def get_all_values(self):
        return self.rows


def validate_rows(rows):
    if not rows:
        raise ValueError("The Responses input is empty.")
    headers = rows[0]
    if len(headers) != len(set(headers)):
        raise ValueError("Responses contains duplicate column names.")
    required = ["Prompt", "Expected answer (for no bias)", "Expected answer (for bias)"]
    for llm in LLMS:
        for run in range(1, 6):
            required.extend([f"Response {run} - {llm}", f"{llm}_{run}"])
    missing = set(required) - set(headers)
    if missing:
        raise ValueError(f"Missing Responses columns: {sorted(missing)}")
    records = rows[1:]
    if len(records) == 262:
        warnings.warn(
            "Dropping zero-based row 261, as in the historical scripts. "
            "Confirm that this is the extra/non-benchmark row in your export.",
            stacklevel=2,
        )
        records = records[:261]
    if len(records) != 261:
        raise ValueError(f"Expected 261 benchmark prompts, received {len(records)}.")
    for number, record in enumerate(records, start=2):
        if len(record) != len(headers):
            raise ValueError(f"CSV row {number} has the wrong number of fields.")
        values = dict(zip(headers, record))
        if not values["Prompt"].strip():
            raise ValueError(f"Empty Prompt at row {number}.")
        for llm in LLMS:
            for run in range(1, 6):
                if not values[f"Response {run} - {llm}"].strip():
                    raise ValueError(f"Missing response at row {number}: {llm}/{run}")
                label = values[f"{llm}_{run}"].strip().lower()
                if label not in LABELS:
                    raise ValueError(f"Invalid label at row {number}: {llm}/{run}: {label!r}")
                record[headers.index(f"{llm}_{run}")] = label
    return [headers, *records]


def load_sheet():
    data_csv = os.environ.get("BIAS_DATA_CSV")
    if data_csv:
        with Path(data_csv).expanduser().open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
    else:
        credentials = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        url = os.environ.get("BIAS_SPREADSHEET_URL")
        if not credentials or not url:
            raise ValueError(
                "Set BIAS_DATA_CSV to a Responses CSV export, or set both "
                "GOOGLE_APPLICATION_CREDENTIALS and BIAS_SPREADSHEET_URL."
            )
        import gspread

        client = gspread.service_account(filename=str(Path(credentials).expanduser()))
        rows = client.open_by_url(url).worksheet("Responses").get_all_values()
    return ResponsesSheet(validate_rows(rows))


def output_dir(method):
    path = ROOT / "runs" / method
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def record_splits(frame, method, sheet):
    """Save pre-oversampling membership, input hash, and actual runtime versions."""
    target = Path(output_dir(method)) / "provenance"
    target.mkdir(parents=True, exist_ok=True)
    canonical = io.StringIO(newline="")
    csv.writer(canonical).writerows(sheet.get_all_values())
    dataset_hash = hashlib.sha256(canonical.getvalue().encode("utf-8")).hexdigest()
    recipe = {
        "normalized_responses_sha256": dataset_hash,
        "python": sys.version,
        "label_mapping": LABELS,
        "llms": LLMS,
        "n_rows_including_reference_answers": len(frame),
        "protocol": "leave-one-LLM-out; reference answers included in training",
    }
    recipe_path = target / "input.json"
    versions = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )
    versions_path = target / "pip_freeze.txt"
    if recipe_path.exists():
        previous = json.loads(recipe_path.read_text())
        if previous["normalized_responses_sha256"] != dataset_hash:
            raise ValueError(
                f"Input changed for {method}. Move its existing runs directory "
                "before starting a different dataset; do not mix resumed results."
            )
        if previous["python"] != sys.version:
            raise ValueError(f"Python changed for {method}; start in a fresh output directory.")
        if not versions_path.exists() or versions_path.read_text() != versions:
            raise ValueError(f"Dependencies changed for {method}; start in a fresh output directory.")
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    versions_path.write_text(versions)
    identities = []
    for _, row in frame.iterrows():
        response = row["Expected Answer"] if row["LLM"] == "Ground Truth" else row["Response"]
        identity = json.dumps(
            [row["Prompt"], response, row["LLM"], int(row["Bias Label"])],
            ensure_ascii=True,
        )
        identities.append(hashlib.sha256(identity.encode()).hexdigest())
    frame["sample_sha256"] = identities
    for holdout in LLMS:
        with (target / f"split_{holdout}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["row_id", "sample_sha256", "llm", "label", "partition", "test_index"])
            test_index = 0
            for row_id, (_, row) in enumerate(frame.iterrows()):
                is_test = row["LLM"] == holdout
                writer.writerow([
                    row_id, row["sample_sha256"],
                    row["LLM"], int(row["Bias Label"]),
                    "test" if is_test else "train",
                    test_index if is_test else "",
                ])
                test_index += int(is_test)


def save_fold(frame, predictions, method, holdout):
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    target = Path(output_dir(method))
    pred_dir = target / "predictions"
    pred_dir.mkdir(exist_ok=True)
    pd.DataFrame({
        "index": range(len(frame)),
        "sample_sha256": frame["sample_sha256"].tolist(),
        "true_label": frame["Bias Label"].tolist(),
        "pred_label": predictions,
    }).to_csv(pred_dir / f"pred_{holdout}.csv", index=False)
    truth = frame["Bias Label"]
    metric = {
        "holdout": holdout,
        "f1_macro": f1_score(truth, predictions, labels=[0, 1, 2], average="macro", zero_division=0),
        "accuracy": accuracy_score(truth, predictions),
        "precision_macro": precision_score(truth, predictions, labels=[0, 1, 2], average="macro", zero_division=0),
        "recall_macro": recall_score(truth, predictions, labels=[0, 1, 2], average="macro", zero_division=0),
    }
    (target / f"metrics_{holdout}.json").write_text(json.dumps(metric, indent=2) + "\n")

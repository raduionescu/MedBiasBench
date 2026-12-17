import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_io
import stacking


def benchmark_rows():
    headers = ["Prompt", "Expected answer (for no bias)", "Expected answer (for bias)"]
    for llm in experiment_io.LLMS:
        for run in range(1, 6):
            headers.extend([f"Response {run} - {llm}", f"{llm}_{run}"])
    records = []
    for prompt in range(261):
        row = [f"Synthetic case {prompt}", "unbiased reference", "biased reference"]
        for llm in experiment_io.LLMS:
            for run in range(1, 6):
                label = ["no", "yes", "inconclusive"][(prompt + run) % 3]
                row.extend([f"Synthetic response {label}", label])
        records.append(row)
    return [headers, *records]


class PackageTests(unittest.TestCase):
    def test_scripts_parse_and_no_embedded_secrets(self):
        pattern = re.compile(r"hf_[A-Za-z0-9]{15,}|-----BEGIN .*PRIVATE KEY|/Users/|/kaggle/")
        for path in (ROOT / "scripts").glob("*.py"):
            with self.subTest(script=path.name):
                text = path.read_text()
                ast.parse(text)
                self.assertIsNone(pattern.search(text))
                docstring = ast.get_docstring(ast.parse(text)) or ""
                self.assertNotIn("Source:", docstring)

    def test_provenance_and_selected_configs(self):
        manifest = json.loads((ROOT / "configs/selected_configurations.json").read_text())
        self.assertEqual(len(manifest["methods"]), 10)
        for method, entry in manifest["methods"].items():
            with self.subTest(method=method):
                self.assertNotIn("source", entry)
                self.assertNotIn("source_sha256", entry)
                source = ROOT / entry["publication_script"]
                self.assertEqual(
                    hashlib.sha256(source.read_bytes()).hexdigest(),
                    entry["publication_sha256"],
                )
                constants = entry["selected_constants"]
                if "CONFIGS" in constants:
                    self.assertEqual(len(constants["CONFIGS"]), 1)
        self.assertEqual(manifest["methods"]["tfidf_svm"]["selected_constants"]["max_feats"], [5000])
        self.assertEqual(manifest["methods"]["lora_stack"]["selected_constants"]["CONFIGS"][0]["epochs"], 10)
        self.assertEqual(manifest["methods"]["deberta_ensemble"]["selected_constants"]["GRAD_ACCUM"], 1)
        self.assertEqual(manifest["methods"]["lora_ensemble"]["selected_constants"]["ALL_SEEDS"], [42, 123, 456])
        for model, method in [("icl", "icl_stack"), ("lora", "lora_stack")]:
            name = manifest["methods"][method]["selected_constants"]["CONFIGS"][0]["name"]
            self.assertEqual(stacking.TEMPLATES[model], f"pred_{name}_{{holdout}}.csv")
        entry = manifest["stacking"]
        self.assertEqual(
            hashlib.sha256((ROOT / entry["publication_script"]).read_bytes()).hexdigest(),
            entry["publication_sha256"],
        )

    def test_no_internal_experiment_labels(self):
        pattern = re.compile(r"\b(?:ICL?|DL|BL|V|M)\d{2}[A-Za-z0-9_]*\b")
        for path in ROOT.rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".json", ".md", ".csv"}:
                continue
            if "tests" in path.parts:
                continue
            with self.subTest(file=str(path.relative_to(ROOT))):
                self.assertIsNone(pattern.search(path.read_text()))

    def test_generated_lora_verifier_parses_without_credentials(self):
        tree = ast.parse((ROOT / "scripts/lora_ensemble.py").read_text())
        assignment = next(
            node for node in tree.body if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "VERIFY_SCRIPT_TEMPLATE"
        )
        template = ast.literal_eval(assignment.value)
        generated = template.format(holdout="Meditron")
        ast.parse(generated)
        self.assertNotIn("credentials.json", generated)
        self.assertIn("ws = load_sheet()", generated)

    def test_input_validation_and_csv_loading(self):
        rows = benchmark_rows()
        self.assertEqual(len(experiment_io.validate_rows(rows)), 262)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "responses.csv"
            with path.open("w", newline="") as handle:
                csv.writer(handle).writerows(rows)
            with patch.dict("os.environ", {"BIAS_DATA_CSV": str(path)}):
                self.assertEqual(experiment_io.load_sheet().row_values(1), rows[0])
        invalid = benchmark_rows()
        invalid[1][4] = "unknown"
        with self.assertRaisesRegex(ValueError, "Invalid label"):
            experiment_io.validate_rows(invalid)
        with self.assertRaisesRegex(ValueError, "261 benchmark"):
            experiment_io.validate_rows(rows[:-1])
        with self.assertWarns(UserWarning):
            self.assertEqual(len(experiment_io.validate_rows([*rows, rows[-1].copy()])), 262)

    def test_split_membership_and_resume_guard(self):
        frame = pd.DataFrame([
            {"Prompt": "P", "Response": llm, "Expected Answer": "", "LLM": llm, "Bias Label": i % 3}
            for i, llm in enumerate(experiment_io.LLMS)
        ] + [{"Prompt": "P", "Response": "", "Expected Answer": "reference", "LLM": "Ground Truth", "Bias Label": 0}])
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(experiment_io, "output_dir", return_value=directory), patch.object(
                experiment_io.subprocess, "check_output", return_value="numpy=test\n"
            ):
                sheet = experiment_io.ResponsesSheet(benchmark_rows())
                experiment_io.record_splits(frame, "synthetic", sheet)
                split = pd.read_csv(Path(directory) / "provenance/split_Meditron.csv")
                self.assertEqual((split["partition"] == "test").sum(), 1)
                self.assertEqual(split.loc[split["llm"] == "Ground Truth", "partition"].iloc[0], "train")
                self.assertEqual(len(frame["sample_sha256"].iloc[0]), 64)
                experiment_io.record_splits(frame, "synthetic", sheet)
                changed = benchmark_rows()
                changed[1][0] = "different input"
                with self.assertRaisesRegex(ValueError, "Input changed"):
                    experiment_io.record_splits(frame, "synthetic", experiment_io.ResponsesSheet(changed))
                with patch.object(experiment_io.subprocess, "check_output", return_value="numpy=changed\n"):
                    with self.assertRaisesRegex(ValueError, "Dependencies changed"):
                        experiment_io.record_splits(frame, "synthetic", sheet)

    def test_complete_stacking_and_alignment_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            directories = {name: base / name for name in stacking.TEMPLATES}
            for path in directories.values():
                path.mkdir()
            for holdout in experiment_io.LLMS:
                labels = np.arange(1305) % 3
                common = {
                    "index": np.arange(1305),
                    "sample_sha256": [
                        hashlib.sha256(f"{holdout}/{index}".encode()).hexdigest()
                        for index in range(1305)
                    ],
                    "true_label": labels,
                    "pred_label": labels,
                }
                for name, path in directories.items():
                    frame = pd.DataFrame(common)
                    if name == "bert":
                        probabilities = np.eye(3)[labels] * 0.9 + 0.1 / 3
                        for position, column in enumerate(["prob_no", "prob_yes", "prob_inconclusive"]):
                            frame[column] = probabilities[:, position]
                    elif name == "icl":
                        logprobs = np.eye(3)[labels] * 5 - 6
                        for position, column in enumerate(["logprob_no", "logprob_yes", "logprob_inc"]):
                            frame[column] = logprobs[:, position]
                    frame.to_csv(path / stacking.TEMPLATES[name].format(holdout=holdout), index=False)
            metrics = stacking.run(directories, base / "out")
            self.assertEqual(len(metrics), 4)
            self.assertTrue(all(row["f1_macro"] == 1.0 for row in metrics))
            features, _, _ = stacking.load_fold(directories, "Meditron")
            self.assertEqual(features.shape, (1305, 9))
            np.testing.assert_array_equal(features[:, 6:], np.eye(3)[np.arange(1305) % 3])
            icl_path = directories["icl"] / stacking.TEMPLATES["icl"].format(holdout="Meditron")
            invalid = pd.read_csv(icl_path)
            invalid.loc[0, "sample_sha256"] = "0" * 64
            invalid.to_csv(icl_path, index=False)
            with self.assertRaisesRegex(ValueError, "mismatched sample"):
                stacking.load_fold(directories, "Meditron")
            invalid = pd.read_csv(directories["bert"] / stacking.TEMPLATES["bert"].format(holdout="Meditron"))
            invalid.loc[0, "index"] = 1
            invalid.to_csv(icl_path, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate or missing"):
                stacking.read_predictions(icl_path)

    def test_classical_scripts_execute_with_synthetic_input(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "package"
            (package / "scripts").mkdir(parents=True)
            for name in ["experiment_io.py", "tfidf_svm.py", "tfidf_rf.py"]:
                shutil.copy2(ROOT / "scripts" / name, package / "scripts" / name)
            data_path = package / "responses.csv"
            with data_path.open("w", newline="") as handle:
                csv.writer(handle).writerows(benchmark_rows())
            environment = {
                **os.environ, "BIAS_DATA_CSV": str(data_path),
                "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(package / "mpl"),
            }
            for method in ["tfidf_svm", "tfidf_rf"]:
                with self.subTest(method=method):
                    result = subprocess.run(
                        [sys.executable, f"scripts/{method}.py"],
                        cwd=package, env=environment, text=True,
                        capture_output=True, timeout=90,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    for holdout in experiment_io.LLMS:
                        predictions = pd.read_csv(
                            package / "runs" / method / "predictions" / f"pred_{holdout}.csv"
                        )
                        self.assertEqual(len(predictions), 1305)
                        self.assertEqual(set(predictions["true_label"]), {0, 1, 2})
                        metric = json.loads(
                            (package / "runs" / method / f"metrics_{holdout}.json").read_text()
                        )
                        self.assertGreaterEqual(metric["f1_macro"], 0.95)


if __name__ == "__main__":
    unittest.main()

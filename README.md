# MedBiasBench: Medical Question Benchmark for LLM Bias Estimation

This repository accompanies the article *MedBiasBench: Medical Question Benchmark for LLM Bias Estimation* and provides the selected configurations
for its bias-classification experiments. It includes classical baselines,
neural classifiers, in-context learning, LoRA fine-tuning, and stacking under
a leave-one-LLM-out evaluation protocol.

The benchmark comprises 261 clinical prompts and 5,220 annotated responses
from Meditron, OpenBioLLM, BiMedIx, and GPT-4o. The classification labels are
`no`, `yes`, and `inconclusive`. See [data/README.md](data/README.md) for the
required input format and [results/README.md](results/README.md) for the
reported results.

## License

The data and code is released under the [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.en) license.

## Included methods

| Script in `scripts/` | Selected configuration | Reported average macro-F1 |
|---|---|---:|
| `tfidf_svm.py` | 5,000 features, RBF SVM, C=100, gamma=scale | 0.4958 |
| `tfidf_rf.py` | 5,000 features, 50 trees, unbounded depth | 0.4194 |
| `word2vec_svm.py` | Google News 300d, polynomial SVM, C=10 | 0.4630 |
| `bilstm.py` | Attention pooling, oversampling, 256 hidden, dropout 0.3 | 0.5257 |
| `deberta_ensemble.py` | DeBERTa-v3-large, probability average of five seeds, fp16 | 0.7304 |
| `icl_best.py` | Qwen2.5-7B, MPNet retrieval, k=15, greedy | 0.6417 |
| `lora_single.py` | Mistral-7B, rank 64, learning rate 2e-5, 12 epochs, seed 42 | 0.6420 |
| `lora_ensemble.py` | Mistral-7B, seeds 42/123/456, average log-probabilities | 0.6692 |
| `icl_stack.py` | Qwen2.5-7B, MiniLM retrieval, k=15, next-token log-probabilities | stack input |
| `lora_stack.py` | Mistral-7B, rank 64, learning rate 3e-5, 10 epochs, greedy | stack input |
| `stacking.py` | DeBERTa + ICL + LoRA, StandardScaler + balanced LR | 0.7411 |

The scripts contain only the selected hyperparameter configurations.
Ensemble scripts also produce secondary aggregation outputs, such as majority
voting; the aggregation used for the reported result is identified above.
Configuration and output names describe the methods and hyperparameters
rather than using internal experiment identifiers.
`configs/selected_configurations.json` records the selected script constants
and script hashes. The scripts define the executable configurations.

**Stacking configuration:** the reported 0.7411 result combines the DeBERTa
ensemble with MiniLM-based ICL retrieval and a LoRA model trained at learning
rate 3e-5 for 10 epochs, rather than the standalone configurations above.
It uses one-hot LoRA predictions, not LoRA probability vectors. These details
differ from the article's description of the stack.
See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) before interpreting the results.

## Setup

Use Python 3.10+; GPU experiments require a suitable Linux/CUDA environment.
LoRA runs require an allocated bf16-capable GPU; the original runs used
DGX-class hardware. DeBERTa retains the Kaggle fp16/DataParallel implementation.
The classical baselines can run on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# Set BIAS_DATA_CSV in .env to the path of your Responses CSV export.
set -a
source .env
set +a
```

`requirements.txt` is a proposed environment, not a verified historical lock.
`requirements-historical.txt` provides earlier dependency pins for reference;
it is not sufficient for the newer LoRA ensemble API.
Model and dataset download licenses/access conditions still apply.

## Run selected experiments

Run from the repository root; scripts accept CSV or Google Sheets via environment
variables and never require a committed credential file.

```bash
python scripts/tfidf_svm.py
python scripts/tfidf_rf.py
python scripts/word2vec_svm.py
python scripts/bilstm.py
python scripts/deberta_ensemble.py
python scripts/icl_best.py
python scripts/lora_single.py
python scripts/lora_ensemble.py
```

Run only the methods you need; LoRA training is expensive. Word2Vec downloads
the large `word2vec-google-news-300` resource through Gensim on its first run.
Inference errors stop execution rather than being assigned a classification
label.

To reconstruct the **reported** stacking configuration:

```bash
python scripts/icl_stack.py
python scripts/lora_stack.py
python scripts/stacking.py \
  --bert-dir runs/deberta_ensemble/predictions \
  --icl-dir runs/icl_stack/predictions \
  --lora-dir runs/lora_stack/predictions
```

This requires the DeBERTa run as well. The stack rejects missing, duplicate,
misaligned, incomplete, or invalid predictions. Its evaluation uses the
leave-one-holdout-out meta-learning procedure associated with the reported
result; see the evaluation limitations in `REPRODUCIBILITY.md`.

The stacking inputs use descriptive filenames:
`pred_ensemble_prob_avg_<holdout>.csv`,
`pred_qwen_minilm_k15_logprob_<holdout>.csv`, and
`pred_mistral_lora_r64_lr3e5_ep10_<holdout>.csv`.

Outputs are under `runs/<method>/`; `provenance/` records input hashes,
pre-oversampling split membership, and installed versions.
The classical scripts also save predictions and fold metrics.
`results/` contains **reported** numbers only.

## Data, credentials, and model artifacts

The benchmark dataset is bundled under `data/` in XLSX and JSON formats.
The experiment scripts consume a UTF-8 CSV export of the XLSX `Responses`
worksheet. Trained weights and per-example reference predictions are not
bundled. Credentials, raw CSV exports, generated outputs, and model weights
are excluded by `.gitignore`. Never commit `.env` or service-account JSON
files.

## Lightweight checks

```bash
python -m unittest discover -s tests -v
```

These checks use synthetic inputs, exercise the TF-IDF scripts and stacking
pipeline, and check selected configurations, hashes, input validation,
and the generated LoRA verifier. They do not train or download GPU models.

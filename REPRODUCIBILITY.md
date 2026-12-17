# Reproducibility and evaluation limitations

## Scope

This repository provides the selected configurations associated with the
article *A Medical Benchmark for Bias Estimation in Large Language Models*.
`results/reported_metrics.csv` contains the reported fold-level macro-F1
scores and their averages.

`configs/selected_configurations.json` records selected constants and SHA-256
script hashes. The runnable implementations are under `scripts/`.
Reported scores are not new measurements obtained by running this repository.

## Implementation details and evaluation limitations

1. **Stack components:** `scripts/stacking.py` implements the configuration
   associated with the 0.7411 result: DeBERTa ensemble probabilities,
   Qwen ICL probabilities from MiniLM retrieval and next-token log-probabilities,
   and one-hot labels from a Mistral LoRA model trained at learning rate 3e-5
   for 10 epochs. The meta-learner uses StandardScaler and balanced logistic
   regression (C=1, lbfgs, max_iter=2000). The article instead describes the
   standalone ICL and LoRA configurations and all-soft probabilities.
   The standalone methods and the actual stack components are supplied
   separately.
2. **DeBERTa implementation:** `scripts/deberta_ensemble.py` uses fp16
   and gradient accumulation **1**, whereas the manuscript says 2.
   Changing this setting would constitute a different training configuration.
3. **LoRA ensemble checkpoint selection:** the script associated with 0.6692,
   `scripts/lora_ensemble.py`, evaluates the held-out LLM every two epochs and
   selects its best checkpoint on that test fold. This is test-set selection,
   not an independent validation protocol; the reported result may be
   optimistic. The implementation retains this checkpoint-selection rule.
4. **Stack leakage:** meta-training uses predictions from the other held-out
   LLM folds, whose base models may themselves have trained on the current
   meta-test LLM. This historical procedure is not nested, leakage-free
   stacking. A corrected nested evaluation would be a separate experiment,
   not a reproduction of 0.7411.
5. **Configuration selection:** the manuscript selected hyperparameters by
   the average scores on all four held-out LLMs. Those scores are therefore
   not an independent estimate after model selection.
6. **Augmentation:** scripts include expert reference-answer examples in
   training in addition to the 5,220 model responses. They do not train
   exclusively on the 3,915 model responses in each fold.

## Environment and numerical reproducibility

`requirements.txt` specifies a proposed execution environment, while
`requirements-historical.txt` provides earlier dependency pins for reference.
Neither is an exact per-experiment lockfile for all reported runs. The LoRA
scripts use newer TRL APIs, with `completion_only_loss=False` and
`packing=False` important for preserving the intended training objective.

The single-seed LoRA and LoRA stacking scripts explicitly set these two options in the
proposed newer TRL environment; they also explicitly set the original
512-token maximum length. The three-seed script includes API
compatibility handling. Different TRL/Transformers versions may still affect
training. Per-experiment environment locks, exact base-model/tokenizer
revision hashes, reference predictions, and trained weights from the reported
runs are not bundled with this repository. Exact historical model revisions
are therefore not specified.

Each new run records installed versions and input hashes. Preserve those
alongside the actual weights, tokenizer, training configuration, and model
revision when reporting reproduction results. The scripts save different
subsets of model artifacts; not every method exports a standalone inference
checkpoint.

With bf16 inference, predictions and log-probabilities can drift after weight
reload or across software stacks. A fixed seed alone does not guarantee
byte-identical predictions. Switching to fp32 or CPU inference does not
automatically eliminate all sources of nondeterminism.

## Runtime behavior

- Hugging Face authentication uses the `HF_TOKEN` environment variable.
  Credentials are not embedded in the scripts.
- Input loading supports a Responses CSV export; labels and
  expected coverage are validated before training.
- Scripts run the selected hyperparameter configuration rather than a full
  hyperparameter search.
- Output paths are relative to the repository.
- Input hashes, actual package versions, and pre-oversampling fold manifests
  are saved. Dataset, Python, or dependency changes cannot be mixed into a
  resumed output directory.
- Classical scripts save predictions, metrics, and plots without requiring
  an interactive window.
- Model inference exceptions stop instead of becoming `inconclusive`.
- The LoRA ensemble's generated verification helper uses the same portable
  input loader rather than embedding credential-file requirements.

Full score reproduction requires the benchmark data and the appropriate
compute resources. Reported metrics are transcriptions of the article's
results, not verified new training results.
See [results/README.md](results/README.md) for the scope of the included results.

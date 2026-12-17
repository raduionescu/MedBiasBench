# Reported classification results

`reported_metrics.csv` contains the fold-level macro-F1 scores and averages
from the main method-comparison table in *A Medical Benchmark for Bias
Estimation in Large Language Models*.
Each fold holds out one of the four response-generating LLMs: Meditron,
OpenBioLLM, BiMedIx, or GPT-4o (`ChatGPT4o` in the data and scripts).

The average is the unweighted mean of four fold macro-F1 scores. Rounded
per-fold values can differ slightly from the reported rounded average.
These values are reported results, not measurements from a new execution of
the scripts in this repository.

Per-example reference predictions and trained model weights are not included.
The aggregate scores alone are insufficient to verify sample-level agreement
with the reported runs. For implementation details and evaluation limitations,
see [REPRODUCIBILITY.md](../REPRODUCIBILITY.md).

Running the scripts generates predictions, metrics, and provenance information
under `runs/<method>/`. Each method's provenance directory contains its input
hash, pre-oversampling fold membership, and installed package versions.
These generated outputs are excluded by `.gitignore`. Before sharing them,
check whether they contain response text and whether distribution is permitted.

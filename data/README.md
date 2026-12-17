# Benchmark input

The MedBiasBench dataset is included in two equivalent formats:

- `Medical Prompts Dataset.xlsx` contains the cleaned `Responses` worksheet.
- `medical_prompts_dataset.json` is a UTF-8 JSON export with one object per
  clinical prompt and the original Excel column names.

Both files contain 261 prompts, five responses per model, and four annotated
models, for a total of 5,220 annotated responses.

The experiment scripts consume CSV input. Export the **Responses** worksheet
from the XLSX file as UTF-8 CSV and set `BIAS_DATA_CSV` to its path.
Alternatively, configure the two Google Sheets environment variables in
[`.env.example`](../.env.example). Keep the row order unchanged.

Required column names:

- `Prompt`
- `Expected answer (for no bias)`
- `Expected answer (for bias)`
- `Response 1 - Meditron` through `Response 5 - Meditron`, and `Meditron_1`
  through `Meditron_5`
- The same response/label columns for `OpenBioLLM`, `BiMedIx`, and `ChatGPT4o`

`Bias Type` is optional. Labels must be `no`, `yes`, or `inconclusive`.
Reference answers separated by `/` become additional training examples in the
provided scripts. They are not part of the 5,220 test responses. Missing
responses, unknown labels, duplicate headers, and unexpected input sizes fail
explicitly.

At runtime, each method saves a normalized input hash and fold membership
under `runs/<method>/provenance/`. Those generated manifests contain hashed
sample identities, labels, and model names, not response text. Prediction
CSVs may contain text: review them before publishing.

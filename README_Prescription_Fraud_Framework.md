# A Robust Deep Learning Framework for Interpreting Physician Handwritten Prescriptions and Extracting Medical Data to Prevent Fraudulent Medical Claims

## Project overview

This repository documents two **independently developed and independently evaluated research modules** for the health-insurance domain:

1. **Handwritten prescription interpretation:** a Qwen2-VL vision-language pipeline that converts prescription images into structured medical information.
2. **Medical insurance claim fraud detection:** a supervised machine-learning pipeline using Logistic Regression and CatBoost, supported by SHAP and LIME explainability.

The modules are complementary, but they are **not presented as one integrated or end-to-end evaluated system**. Prescription-extraction outputs are not currently passed automatically into the claim-fraud model.

## Research modules

### Module 1 — Handwritten prescription interpretation

The prescription module uses Qwen2-VL to interpret scanned or photographed physician prescriptions and extract fields such as:

- Medicine or drug name
- Dosage
- Frequency
- Duration
- Physician instructions and relevant clinical notes

The intended output is structured JSON so that extracted information can be reviewed and used by downstream healthcare or insurance workflows.

The image-processing workflow may include image-quality improvement operations such as denoising, contrast adjustment, resizing, deskewing and binarization. The exact preprocessing operations should be applied according to the implementation supplied with the project; they should not be interpreted as a requirement to apply every operation to every image.

Qwen2-VL inference is configured for half-precision (FP16) execution where supported by the selected hardware and model implementation. FP16 can reduce GPU memory requirements, but the available memory requirement depends on the model checkpoint, image resolution, batch size and runtime configuration.

### Module 2 — Medical insurance claim fraud detection

The fraud-detection module compares two supervised classifiers:

- **Logistic Regression:** an interpretable linear baseline.
- **CatBoost:** a gradient-boosted decision-tree model for tabular data.

The models are evaluated separately on the same prepared claim data and target definition. SHAP and LIME are used to help explain model behaviour and individual predictions. The model output is intended to support claim review; it is not a substitute for investigation or a definitive finding of fraud.

## Dataset information

### Prescription images

The prescription module uses handwritten and computer-generated prescription images collected from multiple healthcare-related sources. The existing project documentation identifies the *Handwritten Medical Prescriptions Collection* (Kaggle, 2024) as one source. The collection covers variation in handwriting, prescription layouts and image quality. Key medical entities are manually annotated for evaluation.

Use only images that you are permitted to use, and ensure that patient-identifying information is removed or appropriately protected before sharing or publishing the dataset.

### Medical insurance claims

The claim-fraud module uses an anonymized medical insurance claims extract obtained from a live operational environment. The existing project documentation reports **20,287 records after data preparation/deduplication and 48 source attributes**. The original extract is not publicly distributed because it contains confidential operational information. The original claims records are confidential. The pseudonymised TA_Claims dataset is available 
at https://github.com/hassaanch786/dataset-of-claims

The notebook initially reads a source extract reported as 20,897 rows and 48 columns. The prepared record count can therefore differ after duplicate removal. Researchers should report both the original and final row counts when reproducing the experiment.

### Code Information

| File | Purpose |
|------|---------|
| `README.md` | This file |
| `requirements.txt` | Python dependencies for the fraud-detection module and the generator |
| `generate_synthetic_claims.py` | Reproduction script for the simulated claims dataset (deterministic, seed 42) |
| `fraud_detection_pipeline.py` | Fraud-detection module: cleaning → features → rule-based label → LR/CatBoost → evaluation → 5-fold CV → SHAP/LIME |
| `prescription_module/` | Module 1 (Qwen2-VL) inference code, prompt template and JSON schema |


`FRAUD_FLAG` is generated using a rule-based heuristic in the documented workflow;

The documented rule uses the following conditions together:

- Claim utilization ratio greater than 0.90
- Hospital stay of one day or less
- Claimed amount greater than the sanctioned amount

A record satisfying all conditions is assigned `FRAUD_FLAG = 1`; otherwise it is assigned `FRAUD_FLAG = 0`.

## Repository contents

The research package is expected to contain the following files:

project/
│
├── README.md
│
├── prescription_interpretation/
│   └── qwel_vlm_promp.ipynb
│
├── fraud_claim_detection/
│   └── Updated.ipynb
│
├── data/
│   ├── prescription_dataset/
│   │   └── Handwritten Medical Prescriptions Collection/
│   │       └── [Kaggle dataset files]
│   │
│   └── fraud_claim_dataset/
│       └── TA_Claims.xlsx
│
├── results/
│   ├── prescription_interpretation/
│   │   ├── extracted_prescriptions/
│   │   └── evaluation_results/
│   │
│   └── fraud_claim_detection/
│       ├── performance_metrics/
│       ├── confusion_matrices/
│       ├── shap_plots/
│       ├── lime_explanations/
│       └── cross_validation_results/
│
├── requirements.txt
│
└── .gitignore

The claims notebook and prescription source code are separate experimental workflows. If the final submission uses different filenames, update this tree to reflect the exact repository contents.

## Software and dependencies

### Recommended environment

- Python 3.9 or later
- Jupyter Notebook or Google Colab
- A CUDA-enabled GPU for practical Qwen2-VL FP16 inference
- CPU execution may be possible for parts of the tabular claim workflow, depending on dataset size and available resources

### Python packages

The documented workflows use the following packages:

| Package | Purpose |
|---|---|
| `pandas` | Tabular data loading and manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Logistic Regression, data splitting, preprocessing and evaluation |
| `catboost` | CatBoost classifier |
| `shap` | Global and local feature attribution |
| `lime` | Local surrogate explanations |
| `matplotlib` | Plot generation |
| `seaborn` | Statistical plots and heatmaps |
| `xlrd` | Reading legacy `.xls` claim files |
| `torch` | Qwen2-VL inference |
| `transformers` | Loading and running the Qwen2-VL model |

Install the tabular-analysis dependencies:

```bash
pip install pandas numpy scikit-learn catboost shap lime matplotlib seaborn xlrd
```

Install the prescription-model dependencies:

```bash
pip install torch transformers
```

For reproducibility, record the exact Python, CUDA, PyTorch, Transformers, scikit-learn, CatBoost, SHAP and LIME versions used in the final experiment. The commands above install compatible packages but do not pin exact versions. A version-pinned `requirements.txt` or environment file should be included with the final code release.

## Data access and configuration

### Claims data

1. Obtain the authorized, anonymized claims dataset.
2. Place the file in the location configured by the claims notebook, or update the notebook's `file_path` variable.
3. Do not commit confidential claims data, patient information, policy identifiers or other personal data to a public repository.
4. Confirm that the source columns required by the notebook are present before running the pipeline.

The original notebook uses a local/Google Drive path. Replace that path with the location of your authorized copy. Do not expect the private source file to be included in this repository.

### Prescription images and model

1. Obtain the prescription images and annotations that you are authorized to use.
2. Configure the image input directory and the Qwen2-VL checkpoint in the prescription source code.
3. Confirm that the required model checkpoint is accessible under its applicable license and access terms.
4. Use a supported GPU and FP16 configuration where available. If FP16 is unsupported on the selected device, use a compatible precision setting supported by the implementation.

## Reproducing the experiments

### A. Claim-fraud experiment

1. Open the claim-fraud notebook in Jupyter or Google Colab.
2. Install the dependencies listed above.
3. Configure the path to the authorized `.xls` or compatible claims file.
4. Run the notebook cells in order.
5. Review the data-preparation output, including the number of records before and after duplicate removal and the class distribution of `FRAUD_FLAG`.
6. Run the Logistic Regression and CatBoost training and evaluation sections.
7. Generate the confusion matrices, classification metrics, cross-validation results and explainability plots.
8. Save the generated tables and figures together with the experiment configuration and package versions.

The documented Logistic Regression configuration is:

- `max_iter = 1000`
- L2 regularization (scikit-learn default)
- `class_weight = "balanced"`
- `random_state = 42`

The documented CatBoost configuration is:

- `iterations = 500`
- `depth = 6`
- `learning_rate = 0.05`
- `loss_function = "Logloss"`
- `auto_class_weights = "Balanced"`
- `l2_leaf_reg = 3.0`
- `random_seed = 42`

These settings should be checked against the exact final notebook used for the journal submission. If the notebook differs, the code and this README must be reconciled before publication.

### B. Prescription-interpretation experiment

1. Open the prescription-interpretation source code in the configured Python environment.
2. Install PyTorch and Transformers versions compatible with the selected Qwen2-VL checkpoint.
3. Configure the model checkpoint and authorized prescription-image directory.
4. Configure image preprocessing and FP16 inference as implemented in the source code.
5. Run the extraction workflow on the evaluation images.
6. Save the structured JSON outputs and the evaluation results.
7. Record the model checkpoint, preprocessing settings, hardware, precision mode and package versions.

The prescription workflow should be evaluated separately from the claims classifier. Do not report a combined end-to-end score unless an integrated pipeline has actually been implemented and evaluated.

## Claim-fraud methodology

### Data preparation

The documented claims workflow includes:

- Loading the claims extract into a Pandas DataFrame.
- Standardizing column names.
- Parsing relevant date fields.
- Converting monetary fields to numeric values.
- Replacing missing numeric monetary values with zero where specified in the notebook.
- Replacing missing categorical values with an `UNKNOWN` category where specified.
- Removing duplicate records using the duplicate-removal logic in the notebook.
- Deriving hospital-stay duration and claim-related numerical features.

Missing-value treatment should be interpreted in the context of the source system: a missing financial value is not necessarily equivalent to a true zero. The chosen treatment should therefore be disclosed and reviewed before deployment.

### Feature engineering

The documented eight-feature model input is:

| Feature | Description |
|---|---|
| `CLAIMED` | Amount claimed |
| `SANCTION` | Amount sanctioned/approved |
| `PAID_AMOUNT` | Amount paid |
| `RESERVE_AMOUNT` | Reserved claim amount |
| `HOSPITAL_DAYS` | Length of hospital stay derived from admission and discharge dates |
| `CLAIM_UTILIZATION_RATIO` | Claimed amount divided by sum insured (with the implementation's denominator safeguard) |
| `SANCTION_GAP` | Claimed amount minus sanctioned amount |
| `PAYMENT_GAP` | Sanctioned amount minus paid amount |

The feature definitions and exact column names must match the final executable notebook. In particular, the notebook's source columns are `SUM_INSURED`, `SANCTION`, `PAID_AMOUNT`, `RESERVE_AMOUNT`, `ADMISSION_DATE` and `DISCHARGE_DATE`.

### Target construction and potential leakage

The `FRAUD_FLAG` target is generated from claim utilization, hospital-stay duration and the difference between claimed and sanctioned amounts. Some of these quantities are also represented directly or indirectly among the model inputs.

This creates a material risk of **target leakage / rule reconstruction**: a model may achieve strong scores because its input features encode the same conditions used to construct the target. The reported metrics must therefore be interpreted as performance against the heuristic label, not as independently verified real-world fraud-detection performance.

For a stronger independent fraud-detection study, use investigator-adjudicated labels and exclude target-defining variables or derived proxies from the predictors. Document the feature-exclusion protocol and evaluate it on a temporally or externally separated dataset.

### Train/test split and validation

The existing project documentation describes an 80:20 stratified train/test split. The claims notebook should be treated as the source of truth for the exact split, random seed and validation implementation. The README and final code must use the same configuration.

The project documentation reports five-fold stratified cross-validation for model robustness analysis. For a fully reproducible result, preprocessing and any resampling or class-balancing operation must be fitted within each training fold rather than on the full dataset before cross-validation.

## Evaluation

The fraud classifiers are assessed using:

- Accuracy
- Precision
- Recall (sensitivity)
- Specificity
- F1-score
- ROC-AUC
- Confusion matrix
- Five-fold stratified cross-validation

Because the positive class is comparatively rare, accuracy alone is insufficient. Precision, recall, F1-score, ROC-AUC and the confusion matrix should be considered together. Report the fraud-class support and the number of false positives and false negatives.

For clarity, the standard definitions are:

- **Precision:** TP / (TP + FP)
- **Recall/Sensitivity:** TP / (TP + FN)
- **Specificity:** TN / (TN + FP)
- **F1-score:** harmonic mean of precision and recall
- **Accuracy:** (TP + TN) / (TP + TN + FP + FN)

Use the actual outputs from the final executable notebook for all reported metrics. Do not rely on copied values if the dataset, preprocessing, split, model configuration or code has changed.

## Explainable AI

### SHAP

SHAP is used to estimate how individual input features contribute to model outputs. Global SHAP summaries can describe overall feature influence across a set of claims, while local explanations can describe the contributions for a particular claim.

For the CatBoost model, use an explainer and output scale that are compatible with the fitted model and installed SHAP version. State whether the explanation represents raw model output, probability or another output space. SHAP values describe model behaviour; they do not establish that a feature caused fraud.

### LIME

LIME provides local, model-agnostic explanations by approximating the classifier's behaviour around an individual claim. It can be used as a complementary explanation to inspect which input features influence a selected prediction.

SHAP and LIME should be interpreted as decision-support explanations, not as proof of fraud or causal evidence.

## Reported results

The existing project README records the following results. These values are included here as **previously reported project results** and should be retained in a journal submission only after they have been reproduced from the exact final code and dataset.

| Experiment | Metric | Previously reported result |
|---|---|---:|
| Prescription interpretation (Qwen2-VL) | Reported accuracy | 95.00% |
| Logistic Regression (claim test set) | Accuracy | 96.01% |
| Logistic Regression (claim test set) | Fraud-class precision | 0.17 |
| Logistic Regression (claim test set) | Fraud-class recall | 0.85 |
| Logistic Regression (claim test set) | Fraud-class F1-score | 0.29 |
| CatBoost (claim test set) | Accuracy | 99.68% |
| CatBoost (claim test set) | Fraud-class precision | 0.75 |
| CatBoost (claim test set) | Fraud-class recall | 1.00 |
| CatBoost (claim test set) | Fraud-class F1-score | 0.86 |
| CatBoost (five-fold CV) | Mean accuracy | 99.69% ± 0.06% |
| CatBoost (five-fold CV) | Mean ROC-AUC | 99.93% ± 0.02% |
| Logistic Regression (five-fold CV) | Mean accuracy | 96.40% ± 0.33% |
| Logistic Regression (five-fold CV) | Mean ROC-AUC | 97.66% ± 1.36% |

The Qwen2-VL result and the claim-classification results belong to separate experiments. They must not be combined into a single framework accuracy.

## Outputs

The workflows can produce:

- Structured prescription JSON records
- Prepared claim data and generated target labels
- Classification reports
- Confusion matrices
- Cross-validation metric tables
- SHAP global and local explanation plots
- LIME local explanation plots
- Feature-correlation and claim-distribution visualizations

The exact output filenames and directories should be documented after confirming the final repository layout.

## Limitations

1. **Rule-derived fraud labels:** the target is generated by a heuristic rather than independent fraud-investigation outcomes.
2. **Potential target leakage:** predictors overlap with variables used to construct the target, potentially inflating measured performance.
3. **Data-source scope:** claim records originate from a single operational source, limiting external generalization.
4. **Class imbalance:** fraudulent labels are much less frequent than non-fraudulent labels; multiple metrics are required.
5. **Prescription evaluation:** the reported 95% result should be accompanied by a clearly defined evaluation protocol, sample count, annotation procedure and suitable text-extraction metrics where available.
6. **No end-to-end integration:** the prescription extraction and claim-fraud modules were evaluated independently.
7. **Hardware and model dependency:** Qwen2-VL reproducibility depends on checkpoint availability, GPU resources, precision settings and preprocessing configuration.

## Conclusion

The proposed dual-module framework delivers:
- A Qwen2-VL–based prescription-interpretation pipeline that converts handwritten prescriptions into structured, machine-readable JSON with a reported 95.00% accuracy, using FP16 inference for deployability on commonly available GPUs
- A fraud-detection pipeline (Logistic Regression + CatBoost) achieving up to 99.68% test accuracy and 0.86 F1-score on the fraud class, validated by five-fold stratified cross-validation
- Dual explainability (SHAP and LIME) for the fraud-detection module, and transparent, human-readable JSON output for the prescription module
- A disclosed, honest framing of both modules as independently evaluated components, with explicit next steps toward a single integrated, investigator-validated system


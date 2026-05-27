# csci1910s26-ResolveNYC

[![Model – Hugging Face](https://img.shields.io/badge/Model-resolvenyc-yellow?logo=huggingface)](https://huggingface.co/Mohamedhiba/resolvenyc)
[![Live Demo – Gradio](https://huggingface.co/spaces/Mohamedhiba/resolvenyc-demo)

Predicting NYC 311 service request resolution time categories with tabular and text models.

## Team

- Hong Wei Chen
- Ei Cho
- Mohamed Hiba
- Farhana Akther

## Quick Links

- Repository: https://github.com/DataScienceAndEngineering/csci1910s26-ResolveNYC
- Project board: https://github.com/orgs/DataScienceAndEngineering/projects/14
- Team page: https://github.com/orgs/DataScienceAndEngineering/teams/resolvenyc
- Issues: https://github.com/DataScienceAndEngineering/csci1910s26-ResolveNYC/issues
- Wiki: https://github.com/DataScienceAndEngineering/csci1910s26-ResolveNYC/wiki

## Project Summary

This project studies how long New York City 311 requests take to resolve using only information available at or near request creation time. The goal is to predict a request's resolution-time category so that agencies can identify likely delays, prioritize high-urgency requests, and better allocate resources.

We frame the problem as a 4-class classification task with mixed target structure: three ordered duration bins for requests that are closed by the dataset observation cutoff, plus a separate unresolved class for requests that remain open at that cutoff.

| Class | Label | Resolution time |
| --- | --- | --- |
| 0 | Fast | Lower tercile of resolved request durations |
| 1 | Medium | Middle tercile of resolved request durations |
| 2 | Slow | Upper tercile of resolved request durations |
| 3 | Unresolved | Still open at the observation cutoff (`Closed Date` missing) |

Exact cutoffs for `Fast`, `Medium`, and `Slow` are computed on the training split of resolved requests via `pd.qcut`, then frozen and applied to validation and test data via `pd.cut` so the bin boundaries never leak from test into train.

The full proposal lives at [docs/proposal.md](docs/proposal.md).

## Data

- Dataset: [311 Service Requests from 2010 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9)
- Source: NYC Open Data
- Format: CSV
- Full size: about 20.4 million rows x 44 columns

### Working Dataset Strategy

To keep the project computationally manageable and reduce class skew, the working dataset will:

- focus on requests from 2019 to 2024
- identify the top 10 complaint types by frequency
- sample roughly 5,000 to 10,000 examples per complaint type
- target a balanced working set of about 50,000 to 100,000 rows
- drop rows missing `Created Date` or `Agency` when those fields are required for features or target construction
- retain rows with missing `Closed Date` and map them to the `Unresolved` class at a fixed observation cutoff
- consider excluding requests created too close to the observation cutoff to reduce right-censoring

## Features And Leakage Rules

Only features available at creation time are allowed in modeling. Planned features include:

- `Complaint Type`
- `Agency`
- `Borough`
- `Location Type`
- `Problem Description`
- `Open Channel Data Type`
- time features derived from `Created Date` such as hour of day, day of week, and month

The project explicitly excludes post-creation leakage such as `Closed Date`, resolution descriptions, agency notes, and other fields that reveal the outcome after the request is processed.

## Modeling Plan

### Baselines

- XGBoost on tabular features plus TF-IDF features from `Descriptor`
- Logistic Regression on TF-IDF text features only

### Deep Learning

- DistilBERT fine-tuning on the `Descriptor` text field for 4-class prediction
- optional multimodal fusion combining a DistilBERT text branch with an MLP over tabular features

The implementation order is: baselines first, text-only DistilBERT second, and multimodal fusion only after the text and tabular pipelines are validated independently.

## Evaluation

- Primary metric: macro-F1
- Secondary metrics: per-class F1, precision, recall
- Additional metrics: accuracy and weighted F1

Training uses a hybrid objective: class-weighted cross-entropy to handle the rare `Unresolved` class, plus a cumulative ordinal penalty so distant label mistakes cost more than off-by-one errors.

Planned experiments include modality ablations, target-bin granularity comparisons, subgroup analysis by agency and borough, and data-volume ablations.

## Repository Structure

This repository uses a Cookiecutter Data Science style layout:

- `data/raw/`: immutable source data
- `data/interim/`: intermediate cleaned outputs
- `data/processed/`: modeling-ready datasets
- `notebooks/`: exploratory analysis and experiments
- `src/resolve_nyc/`: reusable project code
- `models/`: trained model artifacts
- `reports/`: generated reports and figures
- `docs/`: proposal and project documentation
- `references/`: background references and data dictionaries

Within `src/resolve_nyc/`, the intended package structure is:

- `data/`: ingestion and dataset preparation
- `features/`: feature engineering
- `models/`: training and inference
- `visualization/`: plots and reporting utilities

## Environment Setup

From the repository root:

```bash
conda env create -f environment.yml
conda activate resolvenyc
python -m pip install -e .
```

## Common Commands

```bash
make create_environment
make install
make data
make test
make notebook
```

To evaluate a saved checkpoint on the held-out test set:

```bash
python -m resolve_nyc.models.distilbert.eval \
  --model-dir models/distilbert_runs/release_candidate_v2_ordinal \
  --test-path data/processed/distilbert_test.csv \
  --save-results
```

Current `make data` points to `python -m resolve_nyc.data.make_dataset`, which is the starting point for the data pipeline implementation.

## Project Roles

- Mohamed Hiba: ML pipeline lead, model training, DistilBERT fine-tuning, model export, deployment
- Hong Wei Chen: data engineering lead, EDA, ingestion, stratified sampling, feature engineering
- Ei Cho: evaluation and experiments, metrics framework, ablations, per-agency analysis
- Farhana Akther: documentation lead, baseline models, proposal/report/slides

## Milestones

- March 28, 2026: proposal submitted, sampling strategy finalized, EDA notebook started
- April 1-9, 2026: EDA complete, XGBoost and Logistic Regression baselines implemented
- April 16, 2026: baseline review and final target-bin decisions
- April 16-23, 2026: DistilBERT fine-tuning
- April 23-30, 2026: ablations and optional multimodal fusion
- May 1-7, 2026: draft report and visualizations
- May 7-13, 2026: final report and presentation polish
- May 14, 2026: final presentation

## Trained Model

The latest DistilBERT checkpoint is published on HuggingFace: **[Mohamedhiba/resolvenyc](https://huggingface.co/Mohamedhiba/resolvenyc)**

- Loss: class-weighted cross-entropy + cumulative ordinal penalty
- Best checkpoint: epoch 7/9 (early stopping on macro-F1)

| Split | Macro-F1 | Accuracy | Weighted-F1 |
|---|---|---|---|
| Validation (val split from train) | 0.5987 | 71.82% | 0.7009 |
| Test (held-out, corrected bins) | 0.5909 | 75.02% | 0.7389 |

Note: test-set bins are frozen from the training distribution — previously this was broken and test labels were computed independently, which has been fixed.

### Inference

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tokenizer = AutoTokenizer.from_pretrained("Mohamedhiba/resolvenyc")
model = AutoModelForSequenceClassification.from_pretrained(
    "Mohamedhiba/resolvenyc",
    trust_remote_code=True
)
model.eval()

text = "Loud music coming from the apartment upstairs"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)

with torch.no_grad():
    logits = model(**inputs).logits

probs = torch.softmax(logits, dim=-1).squeeze().tolist()
pred = logits.argmax().item()
labels = {0: "Fast", 1: "Medium", 2: "Slow", 3: "Unresolved"}
print(f"Prediction: {labels[pred]}")
print(f"Probabilities: { {k: round(v, 3) for k, v in zip(labels.values(), probs)} }")
```

`trust_remote_code=True` is required because the model uses a custom two-layer classification head instead of the standard DistilBERT head.

## References

- SWIFT: https://www.sciencedirect.com/science/article/pii/S1574119220301449
- DistilBERT: https://arxiv.org/abs/1910.01108
- XGBoost: https://arxiv.org/abs/1603.02754
- TabNet: https://arxiv.org/abs/1908.07442
- Multimodal fusion for urban event prediction: referenced in the proposal as optional background for the combined model design

See [docs/proposal.md](docs/proposal.md) for the full project proposal, prior work notes, evaluation plan, risks, and sprint issue breakdown.

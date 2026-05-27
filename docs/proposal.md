# CSCI 1910 - Deep Neural Networks

## Project Proposal

**Team ResolveNYC**  
Hong Wei Chen  
Ei Cho  
Mohamed Hiba  
Farhana Akther

**Project:** Predicting 311 Service Request Resolution Time

## 1. Problem Statement

New York City residents submit millions of 311 service requests annually, covering noise complaints, sanitation issues, and infrastructure failures. City agencies such as NYPD, DOT, and DSNY must triage and resolve these requests efficiently, yet resolution times vary widely based on complaint type, agency, location, and temporal factors.

This project aims to predict the resolution time category of a 311 service request using only information available at or near the time the request is created, with no post-creation leakage. Accurate predictions can help agencies prioritize high-urgency requests, allocate resources more effectively, and surface systematic delays by complaint class or borough.

We frame the task as multi-class classification: given a new 311 request, predict which resolution-time bin it falls into, where bins are defined over actual resolution durations.

## 2. Data Description

- **Dataset:** [311 Service Requests from 2010 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9)
- **Format:** CSV
- **Source:** NYC Open Data
- **Full size:** about 20.4 million rows x 44 columns

### 2.1 Sampling Strategy

Querying even a single day of data returns roughly 12,000 rows, with noise complaints dominating the distribution. Rather than ingesting the full dataset, we will use a stratified sampling strategy:

1. Identify the top 10 complaint types by frequency.
2. Sample roughly 10,000 examples per selected complaint type.
3. Target a class-balanced working dataset of about 100,000 rows.
4. Restrict the time range to 2019 through 2024 to reduce concept drift.
5. Remove rows with missing `Created Date` or `Agency` when those fields are required for features or target construction.
6. Retain rows with missing `Closed Date` and map them to the unresolved class at a fixed observation cutoff.
7. Optionally exclude requests created too close to the observation cutoff to reduce right-censoring.

### 2.2 Target Variable Construction

Resolution time for closed requests is defined as:

`Closed Date - Created Date`, measured in hours.

The target has a mixed structure:

- Classes `0` through `2` are ordered bins over resolution duration for requests that are closed by the observation cutoff.
- Class `3` is a separate categorical outcome for requests that remain open at the observation cutoff.

To make this explicit, we define four classes as follows:

| Class | Label | Resolution Time |
| --- | --- | --- |
| 0 | Fast | Lower tercile of resolved request durations |
| 1 | Medium | Middle tercile of resolved request durations |
| 2 | Slow | Upper tercile of resolved request durations |
| 3 | Unresolved | Still open at the observation cutoff (`Closed Date` null) |

The exact cutoffs for `Fast`, `Medium`, and `Slow` will be computed on the training split of resolved requests during EDA, then frozen and reused for validation and test data.

Issue `#30` updates the training objective to better match the label structure observed in the data. The DistilBERT model now uses a hybrid loss made of:

- inverse-frequency class-weighted cross-entropy, to prevent the rare `Unresolved` class from being ignored
- a cumulative ordinal penalty, to make mistakes farther from the true class more costly than off-by-one errors

### 2.3 Feature Engineering

Only features available at request creation time will be used. Planned features include:

- `Complaint Type`
- `Agency`
- `Borough`
- `City`
- `Location Type`
- `Descriptor` as a free-text field for NLP
- `Incident Zip`
- optional `Latitude` and `Longitude`
- hour of day, day of week, month, and year derived from `Created Date`

Post-creation fields such as `Closed Date`, resolution descriptions, agency notes, or other downstream outcomes are excluded to prevent leakage.

## 3. Prior Work

### 3.1 SWIFT: Temporal Modeling of 311 Response Times

SWIFT predicts 311 service response times using sparse Gaussian Conditional Random Fields and models temporal dynamics across agencies. Our work differs by using deep learning models and multi-class time-bin classification instead of direct regression.

Link: https://www.sciencedirect.com/science/article/pii/S1574119220301449

### 3.2 DistilBERT

DistilBERT is a distilled version of BERT that preserves most of BERT's language understanding capacity with fewer parameters. We use DistilBERT as the primary text encoder for `Descriptor`, following its strong performance on text classification tasks.

Link: https://arxiv.org/abs/1910.01108

### 3.3 XGBoost

XGBoost is the primary non-deep-learning baseline for structured prediction tasks. We use it on metadata features and TF-IDF text features as a strong tabular baseline.

Link: https://arxiv.org/abs/1603.02754

### 3.4 TabNet

TabNet is a deep architecture for tabular learning with sequential attention over features. It provides a deep tabular baseline that complements the transformer text branch.

Link: https://arxiv.org/abs/1908.07442

### 3.5 Multimodal Fusion for Urban Event Prediction (Yao et al., 2018)

Prior work on fusing structured metadata with text for urban prediction tasks motivates our optional multimodal model that combines tabular and language representations.

## 4. Proposed Approach

### 4.1 Baselines

- Tabular-only XGBoost using one-hot encoded metadata and TF-IDF features on `Descriptor`
- Logistic Regression on TF-IDF text features only

These baselines establish a macro-F1 floor before investing in larger deep learning models.

### 4.2 Deep Learning Approach 1: Text Transformer

We will fine-tune DistilBERT on the `Descriptor` text field for 4-class resolution-bin prediction.

Planned head:

`[CLS] -> Linear(768, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 4)`

Planned training setup:

- optimizer: AdamW
- schedule: linear warmup with cosine decay
- max sequence length: 128 tokens
- loss: class-weighted cross-entropy plus cumulative ordinal penalty

### 4.3 Deep Learning Approach 2: Optional Multimodal Fusion

- text branch: DistilBERT `[CLS]` embedding, 768 dimensions
- tabular branch: MLP over one-hot encoded and normalized numeric features
- fusion: concatenate both embeddings, project, then classify with softmax

We expect multimodal fusion to outperform single-modality models if tabular features carry signal that is complementary to text.

The implementation sequence is baselines first, text-only DistilBERT second, and multimodal fusion only after the single-modality pipelines are validated independently.

## 5. Evaluation Plan

### 5.1 Metrics

- **Primary:** macro-F1
- **Secondary:** per-class F1, precision, recall
- **Tertiary:** accuracy and weighted F1
- **If reframed as regression:** MAE and RMSE on raw resolution hours

### 5.2 Success Criteria

- baseline cleared: XGBoost macro-F1 greater than 0.40 on the held-out test set
- DL approach 1 cleared: DistilBERT macro-F1 greater than the XGBoost baseline
- strong result: macro-F1 greater than 0.60 on the 4-class problem
- failure signal: macro-F1 less than 0.30, suggesting leakage, poor target definition, or insufficient predictive signal

### 5.3 Ablation Studies

- text-only vs. tabular-only vs. combined inputs
- compare 2-class, 3-class, and 4-class target bins
- evaluate subgroup performance by agency and borough
- train on 10k, 50k, and 100k samples to assess data efficiency
- compare DistilBERT sequence lengths of 64, 128, and 256

### 5.4 Scope Controls

- restrict data to 2019 through 2024
- use only the top 10 complaint types
- exclude rows where processing time is likely dominated by external workflows such as permit-related handling

## 6. Team Roles

| Name | Primary Role | Secondary Role | Key Tasks |
| --- | --- | --- | --- |
| Mohamed Hiba | ML Pipeline Lead | Model Training | PyTorch training loop, DistilBERT fine-tuning, model export, HuggingFace and Cloud Run deployment |
| Hong Wei Chen | Data Engineering Lead | EDA | NYC Open Data ingestion, stratified sampling, feature engineering, data pipeline |
| Ei Cho | Evaluation and Experiments | Ablation Studies | Metrics framework, ablation scripts, results visualization, per-agency analysis |
| Farhana Akther | Documentation Lead | Baseline Models | Proposal writing, wiki, XGBoost and Logistic Regression baselines, final report and presentation slides |

## 7. Timeline

| Date | Milestone |
| --- | --- |
| March 28, 2026 | Proposal submitted, data sampling strategy finalized, EDA notebook started |
| April 1-9, 2026 | Spring recess async work: EDA complete, baseline models implemented |
| April 16, 2026 | Baseline results reviewed, target bins finalized |
| April 16-23, 2026 | DistilBERT fine-tuning and evaluation |
| April 23-30, 2026 | Ablation studies and optional multimodal fusion |
| May 1-7, 2026 | Draft report and visualizations complete |
| May 7-13, 2026 | Final report polished, slides finalized, presentation rehearsed |
| May 14, 2026 | Final presentation |

## 8. Risk Register

| Risk | Mitigation |
| --- | --- |
| Dataset size above 20 million rows | Use top-10 complaint-type sampling and never ingest the full dataset locally |
| Class imbalance | Use stratified sampling, class weights, and monitor macro-F1 and per-class metrics |
| Feature leakage | Restrict all inputs to fields available at request creation time and audit columns before modeling |
| Target-definition noise | Freeze an observation cutoff, validate resolved-duration bin boundaries with EDA, and map open requests to Class 3 |
| Confounding by agency | Include per-agency analysis and consider agency-stratified evaluation |
| Compute limits | Use Colab Pro or Kaggle GPU; aim for DistilBERT training that fits within about 16 GB VRAM |
| Spring recess coordination | Split async tasks clearly and review progress at the April 16 team sync |

## 9. GitHub Issues And Task Breakdown

The following issues are planned for the sprint before the April 16, 2026 sync:

| # | Issue Title | Assignee | Status | Due |
| --- | --- | --- | --- | --- |
| 8 | EDA: sample top 10 complaint types, 50k rows, plot distributions | Hong Wei | Todo | April 5, 2026 |
| 9 | Define and justify 4-class resolution bins from EDA output | Hong Wei and Ei Cho | Todo | April 7, 2026 |
| 10 | Implement XGBoost baseline using tabular plus TF-IDF features | Farhana | Todo | April 9, 2026 |
| 11 | Implement Logistic Regression text-only baseline | Farhana | Todo | April 9, 2026 |
| 12 | Set up DistilBERT fine-tuning script with PyTorch and Hugging Face | Mohamed | Todo | April 16, 2026 |
| 13 | Build evaluation framework with macro-F1, per-class report, and confusion matrix | Ei Cho | Todo | April 9, 2026 |
| 14 | Add prior work references to `proposal.md` | Farhana | Done | March 28, 2026 |
| 15 | Wiki: update project plan, data strategy, and team roles | All | Todo | April 5, 2026 |

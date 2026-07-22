# Pro-Russian Disinformation Detection Pipeline

This repository contains a research-oriented inference pipeline for generating model-based classifications of text according to a project-specific annotation scheme for potentially pro-Russian disinformation narratives. It utilizes the **MixedBread AI** embedding model to convert text into vectors, followed by two pre-trained **CatBoost** models to assign severity scores and narrative labels.

## Project Structure

```text
├── Results/
│   ├── embedding_model/               # Local cache for the HuggingFace model
│   ├── catboost_tweet_multiclass_model_tuned.cbm  # Model A: Severity Classifier
│   └── catboost_narrative_model.cbm               # Model B: Narrative Specialist
├── src/
│   ├── create_embeddings_from_text.py # Script: Text -> Vector Embeddings
│   └── run_inference.py               # Script: Embeddings -> Disinfo Predictions
├── requirements.txt                   # Project dependencies
└── README.md
```

## Workflow Overview

This pipeline processes raw tweet text through three distinct stages:

1.  **Embedding Generation:**
    *   **Model:** `mixedbread-ai/deepset-mxbai-embed-de-large-v1` (via HuggingFace).
    *   **Method:** Converts input text into 1024-dimensional vectors.
    *   **Configuration:** Uses `CLS` token pooling (or mean pooling depending on configuration) with a max sequence length of 512.
    *   *Script:* `src/create_embeddings_from_text.py`

2.  **Severity Classification (Model A):**
    *   **Input:** 1024-dim Vectors.
    *   **Model:** `catboost_tweet_multiclass_model_tuned.cbm`
    *   **Task:** Binary Classification — Clean (0) vs. Disinformation (1-3), according to the project-specific annotation scheme.
    *   **Metrics:** Optimized for F1-Score using Ray Tune and Optuna.

3.  **Narrative Classification (Model B):**
    *   **Input:** Vectors (only for samples where Severity > 0).
    *   **Model:** `catboost_narrative_model.cbm`
    *   **Task:** Multi-Class Classification (Narratives A through M).
    *   **Strategy:** Trained with `SqrtBalanced` class weights to handle rare narratives.

## Models Included

| Model Name | Type | Target | Key Parameters |
| :--- | :--- | :--- | :--- |
| **MixedBread AI** | Transformer | Text Embeddings | `deepset-mxbai-embed-de-large-v1` |
| **Severity Classifier** | CatBoost | Binary (0 vs 1-3) | Loss: `Logloss`, Tuned Depth & Regularization |
| **Narrative Specialist** | CatBoost | Multi-Class (A-M) | Loss: `MultiClass`, Metric: `TotalF1` (Macro) |

## Setup & Installation

### Prerequisites
*   Python 3.10+
*   GPU (CUDA or MPS) recommended for embedding generation.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/RUDisinfo/RUDisinfo_EN.git
    cd RUDisinfo_EN
    ```

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

    *Note: If you are using NLTK for the first time, you may need to download stopwords:*
    ```python
    import nltk
    nltk.download('stopwords')
    nltk.download('punkt')
    ```

## Usage

### Step 1: Generate Embeddings
This step loads `mixedbread-ai/deepset-mxbai-embed-de-large-v1`, processes your input CSV, and saves the vector representations.

**Input CSV format:** Must contain a column `original_tweet_text` and `tweet_id`.

```bash
python src/create_embeddings_from_text.py
```
*Note: The script automatically detects CUDA or MPS (Apple Silicon) acceleration.*

### Step 2: Run Inference
The following Python script demonstrates how to load the generated embeddings and apply the CatBoost models.

```python
import catboost as cb
import pandas as pd
import numpy as np

# 1. Load Models
severity_model = cb.CatBoostClassifier()
severity_model.load_model("Results/catboost_tweet_multiclass_model_tuned.cbm")

narrative_model = cb.CatBoostClassifier()
narrative_model.load_model("Results/catboost_narrative_model.cbm")

# 2. Load Embeddings (Output from Step 1)
# Ensure columns match: emb_0 ... emb_1023
df_embeddings = pd.read_csv("Results/tweet_embeddings.csv")
ids = df_embeddings['tweet_id']
X = df_embeddings.drop(columns=['tweet_id']) 

# 3. Predict Severity
severity_preds = severity_model.predict(X)
severity_probs = severity_model.predict_proba(X)[:, 1]

# 4. Predict Narratives (Conditional)
# Only classify narratives for tweets flagged as disinformation (Severity > 0)
disinfo_indices = np.where(severity_preds > 0)[0]

if len(disinfo_indices) > 0:
    X_disinfo = X.iloc[disinfo_indices]
    narrative_preds = narrative_model.predict(X_disinfo)
    
    # Create Results DataFrame
    results = pd.DataFrame({
        'tweet_id': ids.iloc[disinfo_indices],
        'severity_score': severity_probs[disinfo_indices],
        'narrative': narrative_preds.flatten()
    })
    print(results.head())
else:
    print("No input was classified as positive at the configured decision threshold.")
```

## Narrative Class Map

The **Narrative Specialist** maps predictions to the following categories (derived from EUvsDisinfo):

| Code | Narrative Theme |
| :--- | :--- |
| **A** | The "Elite" vs. The People |
| **B** | "Threatened Values" |
| **C** | Lost Sovereignty / Puppet State |
| **D** | Imminent Collapse / Failed State |
| **E** | Hahaganda (Ridicule) |
| **F-M** | *Specific geopolitical narratives (NATO, War justification, etc.)* |

## Limitations and Responsible Use

This repository provides a research-oriented model for classifying text according
to a project-specific annotation scheme for potentially pro-Russian
disinformation narratives. Model outputs are probabilistic predictions, not
factual determinations about the accuracy, intent, or origin of content.

The underlying data were collected in 2023. Political discourse, terminology,
platform dynamics, and disinformation narratives may have changed since then.
The model has not necessarily been evaluated on data collected after 2023, on
other platforms, or in other linguistic and political contexts.

Predictions may be affected by missing context, quotations, irony, sarcasm,
translation, and annotation uncertainty. Results should be reviewed in context
and must not be used as the sole basis for moderation, sanctions, profiling, or
decisions affecting individuals. Model outputs must not be used to publicly
label, accuse, identify, or target individuals, accounts, organisations, or
groups as disseminators of disinformation.

The software and models are provided for research purposes on an "as is" basis,
without warranty regarding accuracy, completeness, or suitability for a
particular purpose. The authors and contributors do not endorse, authorise, or
accept responsibility for downstream interpretations, publications, or actions
based on model outputs.

## License

Unless stated otherwise, the source code in this repository is licensed under
the [Apache License 2.0](LICENSE).

The trained CatBoost model files in `Results/` are provided for research
purposes. The training data are not included in this repository. Third-party
models and dependencies are subject to their respective licences and terms.

## Citation & References

*   **Embedding Model:** `mixedbread-ai/deepset-mxbai-embed-de-large-v1` via HuggingFace.
*   **Taxonomy:** Narrative definitions are derived from  Amanatullah et al., 2023, EUvsDisinfo, NATO StratCom, The Euro-Atlantic Resilience Centre, and Paul and Matthews, 2016.
*   **Algorithm:** CatBoost: unbiased boosting with categorical features from Prokhorenkova et al. (2017)

---

### Project: **Datengestützte Analyse von Hate Speech und die Auswirkungen der Regulierung in Deutschland**  
*Funded by Deutsche Stiftung Friedensforschung*  
**Lead Authors:** *Olga Slivko*, *Raphaela Andres*, *Jacob Schildknecht* and *Heiko Paulheim*  
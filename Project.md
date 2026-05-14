# Toxic Comment Classifier — Full System Spec


> **"Build this project end to end, one module at a time, starting with the repo scaffold."**

---

## Project Overview

Multi-label toxic comment classifier with a full ML system around it:
- Fine-tune **DistilBERT** (PyTorch + HuggingFace) and **BERT** (TensorFlow/Keras) on 159,571 comments across 6 toxicity labels
- **Scikit-learn TF-IDF + Logistic Regression** baseline for benchmarking
- **LangChain** orchestration for preprocessing chains, prompt templating, and agent routing
- **MongoDB** for prediction logging and experiment tracking
- **FastAPI** serving layer with a reusable `InferenceClass`
- **Matplotlib + Pandas** for evaluation dashboards

Target metrics: Macro ROC-AUC ≥ 0.987, Threat F1 +26 pts over baseline.

---

## Dataset

- **Source:** [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data)
- **File:** `data/train.csv` (download manually from Kaggle and place here)
- **Size:** 159,571 rows
- **Labels (6):** `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`
- **Format:**
  ```
  id, comment_text, toxic, severe_toxic, obscene, threat, insult, identity_hate
  ```
- **Class imbalance:** threat and identity_hate are heavily underrepresented (~0.3% and ~1.1%) — handle with weighted loss and per-label thresholds

---

## Repo Structure

```
toxic-classifier/
├── data/
│   ├── train.csv                  # Raw Kaggle data (add to .gitignore)
│   ├── processed/
│   │   ├── train_clean.parquet
│   │   ├── val_clean.parquet
│   │   └── test_clean.parquet
├── models/
│   ├── distilbert/                # PyTorch HF checkpoints
│   ├── bert_keras/                # TF/Keras SavedModel
│   └── sklearn_baseline/         # joblib pickle
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_pipeline.py
│   ├── train_pytorch.py
│   ├── train_keras.py
│   ├── train_baseline.py
│   ├── ensemble.py
│   ├── mongo_client.py
│   ├── inference.py
│   ├── evaluate.py
│   └── api.py
├── notebooks/
│   └── eda.ipynb
├── tests/
│   ├── test_pipeline.py
│   ├── test_inference.py
│   └── test_api.py
├── requirements.txt
├── .env.example
├── .gitignore
├── docker-compose.yml
└── README.md
```

---

## Environment & Dependencies

### `.env.example`
```env
MONGO_URI=mongodb://localhost:27017
MONGO_DB=toxic_classifier
HF_TOKEN=your_huggingface_token
MODEL_PATH=./models/distilbert
KERAS_MODEL_PATH=./models/bert_keras
SKLEARN_MODEL_PATH=./models/sklearn_baseline/model.joblib
THRESHOLD_CONFIG=./models/thresholds.json
LOG_LEVEL=INFO
```

### `requirements.txt`
```
# Core ML
torch>=2.1.0
transformers>=4.38.0
datasets>=2.18.0
accelerate>=0.27.0
tokenizers>=0.15.0

# TensorFlow / Keras
tensorflow>=2.15.0
keras>=2.15.0

# Scikit-learn
scikit-learn>=1.4.0
joblib>=1.3.0

# LangChain
langchain>=0.1.0
langchain-community>=0.0.20
langchain-core>=0.1.0

# MongoDB
pymongo>=4.6.0
motor>=3.3.0          # async MongoDB driver for FastAPI

# Data
pandas>=2.2.0
numpy>=1.26.0
pyarrow>=15.0.0

# API
fastapi>=0.110.0
uvicorn[standard]>=0.27.0
pydantic>=2.6.0

# Evaluation & Viz
matplotlib>=3.8.0
seaborn>=0.13.0
scikit-learn>=1.4.0

# Utilities
python-dotenv>=1.0.0
tqdm>=4.66.0
loguru>=0.7.0
```

---

## Module Specs

### `src/config.py`

```python
"""
Central config — reads from .env.
All other modules import from here, never from os.environ directly.
"""
from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    mongo_uri: str
    mongo_db: str
    hf_token: str | None = None
    model_path: Path
    keras_model_path: Path
    sklearn_model_path: Path
    threshold_config: Path
    log_level: str = "INFO"

    # Training hyperparams
    max_seq_len: int = 128
    batch_size: int = 32
    epochs: int = 3
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    fp16: bool = True
    seed: int = 42

    # Labels
    labels: list[str] = [
        "toxic", "severe_toxic", "obscene",
        "threat", "insult", "identity_hate"
    ]

    class Config:
        env_file = ".env"

settings = Settings()
LABELS = settings.labels
```

---

### `src/data_pipeline.py`

**Purpose:** Load raw CSV, clean text, split, and run through a LangChain preprocessing chain.

**What to build:**

```python
"""
data_pipeline.py

Steps:
1. Load data/train.csv with pandas
2. Clean text:
   - lowercase
   - strip HTML tags (regex or BeautifulSoup)
   - remove excessive whitespace/newlines
   - optionally remove URLs
3. LangChain SequentialChain:
   - Step 1: PromptTemplate that sends comment to Claude/OpenAI for language detection
             (skip if non-English, flag in DB)
   - Step 2: LLMChain that generates a 1-sentence "cleaned intent" summary
             (useful as an augmented feature for borderline cases)
   - NOTE: LangChain steps are OPTIONAL — wrap in try/except and fall back
           to plain text if LLM is unavailable (for offline training)
4. Stratified multi-label split: 80/10/10 train/val/test
   - Use iterative-stratification (pip install iterative-stratification)
   - or sklearn multilabel_train_test_split workaround
5. Save to data/processed/ as parquet
6. Print class distribution per label

Key classes/functions to implement:
- clean_text(text: str) -> str
- build_langchain_preprocessor() -> SequentialChain
- run_pipeline(csv_path: str, use_langchain: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
"""
```

**LangChain chain design:**
```python
# Pseudocode — implement this pattern:
from langchain.chains import SequentialChain, LLMChain
from langchain.prompts import PromptTemplate

lang_detect_prompt = PromptTemplate(
    input_variables=["comment"],
    template="Detect the language of this comment. Reply with only the ISO 639-1 code.\n\nComment: {comment}"
)

intent_prompt = PromptTemplate(
    input_variables=["comment"],
    template="In one sentence, what is the core intent of this comment? Be neutral.\n\nComment: {comment}"
)

# Chain: comment -> language -> intent summary
# Store language + intent in the dataframe as extra columns
```

---

### `src/train_pytorch.py`

**Purpose:** Fine-tune DistilBERT for multi-label classification using PyTorch + HuggingFace.

```python
"""
train_pytorch.py

Architecture:
- Base model: distilbert-base-uncased (66M params)
- Head: Linear(768, 6) + Sigmoid (applied at inference, not training)
- Loss: BCEWithLogitsLoss with pos_weight for class imbalance
- Optimizer: AdamW with weight decay 0.01
- Scheduler: linear warmup then cosine decay
- FP16: use torch.cuda.amp.GradScaler

Training loop:
1. Tokenize with DistilBertTokenizerFast, max_length=128, padding, truncation
2. Build torch Dataset and DataLoader (train/val)
3. Per epoch:
   a. Forward pass
   b. Compute BCEWithLogitsLoss
   c. Backward + grad clip (max_norm=1.0)
   d. Scheduler + optimizer step
   e. Eval on val set: compute per-label ROC-AUC and macro average
4. Save best checkpoint (by macro ROC-AUC) to models/distilbert/
5. Push to HuggingFace Hub at end if HF_TOKEN is set

Key functions:
- compute_pos_weights(df: pd.DataFrame) -> torch.Tensor
- ToxicDataset(torch.utils.data.Dataset)
- train_epoch(model, loader, optimizer, scaler, scheduler, device) -> float
- eval_epoch(model, loader, device) -> dict[str, float]
- train(config: Settings) -> None

Logging:
- Log per-epoch metrics to MongoDB via mongo_client.log_experiment()
- Print tqdm progress bars
"""
```

**Model class:**
```python
# Implement this class:
class DistilBertToxic(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.dim, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0]  # CLS token
        return self.classifier(self.dropout(pooled))
        # Returns raw logits — BCEWithLogitsLoss expects logits
```

---

### `src/train_keras.py`

**Purpose:** Fine-tune BERT using TensorFlow/Keras — same task, different framework.

```python
"""
train_keras.py

Architecture:
- Base: TFBertModel from transformers (bert-base-uncased)
- Head: Dense(6, activation='sigmoid')
- Loss: BinaryCrossentropy
- Optimizer: Adam with lr schedule (linear warmup)
- Mixed precision: tf.keras.mixed_precision.set_global_policy('mixed_float16')

Steps:
1. Tokenize with BertTokenizerFast -> convert to tf.data.Dataset
2. Build Keras functional model:
   inputs = [input_ids, attention_mask]
   bert_out = TFBertModel(inputs)
   cls = bert_out.last_hidden_state[:, 0, :]
   output = Dense(6, activation='sigmoid')(Dropout(0.3)(cls))
3. Compile with BinaryFocalCrossentropy (handles imbalance better)
4. Use ModelCheckpoint callback saving best val_auc
5. EarlyStopping on val_auc, patience=2
6. Save as SavedModel to models/bert_keras/

Key functions:
- build_model(model_name: str) -> tf.keras.Model
- make_tf_dataset(df: pd.DataFrame, tokenizer, batch_size: int) -> tf.data.Dataset
- train(config: Settings) -> None

Metrics to track: AUC (per label), BinaryAccuracy
"""
```

---

### `src/train_baseline.py`

**Purpose:** TF-IDF + Logistic Regression baseline for benchmarking.

```python
"""
train_baseline.py

Pipeline (sklearn Pipeline object):
1. TfidfVectorizer:
   - analyzer='word'
   - ngram_range=(1, 2)
   - max_features=100_000
   - sublinear_tf=True
2. MultiOutputClassifier(LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs'))

Steps:
- Fit on train set
- Predict probabilities on val set
- Compute per-label ROC-AUC and macro average
- Save with joblib to models/sklearn_baseline/model.joblib
- Log metrics to MongoDB

Expected output: Macro ROC-AUC ~0.941 (this is the baseline to beat)
"""
```

---

### `src/ensemble.py`

**Purpose:** Combine predictions from all three models.

```python
"""
ensemble.py

Two strategies to implement (configurable via config):

1. SIMPLE AVERAGE:
   final_prob = (pytorch_prob + keras_prob + sklearn_prob) / 3

2. STACKED META-CLASSIFIER:
   - Collect OOF (out-of-fold) predictions from all 3 models on val set
   - Stack as features: shape (N, 18) = 3 models × 6 labels
   - Train a LogisticRegression meta-learner per label
   - At inference: get probs from all 3 -> meta-learner -> final prob

Key class:
class EnsembleClassifier:
    def __init__(self, pytorch_model, keras_model, sklearn_model, strategy='average')
    def predict_proba(self, texts: list[str]) -> np.ndarray  # shape (N, 6)
    def fit_meta(self, val_texts, val_labels) -> None
    def save(self, path: str) -> None
    def load(self, path: str) -> None
"""
```

---

### `src/mongo_client.py`

**Purpose:** All MongoDB interactions — two collections.

```python
"""
mongo_client.py

Collections:
1. predictions:
   {
     _id: ObjectId,
     comment: str,
     comment_hash: str,          # sha256 for dedup
     timestamp: datetime,
     model_version: str,
     label_probs: {               # raw probabilities
       toxic: float,
       severe_toxic: float,
       obscene: float,
       threat: float,
       insult: float,
       identity_hate: float
     },
     label_predictions: {         # after threshold
       toxic: bool,
       ...
     },
     thresholds_used: dict,
     latency_ms: float,
     source: str                  # 'api' | 'batch' | 'notebook'
   }

2. experiments:
   {
     _id: ObjectId,
     run_id: str,                 # uuid4
     timestamp: datetime,
     model_type: str,             # 'distilbert' | 'bert_keras' | 'baseline' | 'ensemble'
     hyperparams: dict,
     epoch_metrics: [             # one entry per epoch
       {epoch: int, train_loss: float, val_roc_auc: float, per_label_auc: dict}
     ],
     final_metrics: {
       macro_roc_auc: float,
       per_label: dict,
       threat_f1: float
     },
     model_path: str
   }

Key functions:
- get_db() -> pymongo.database.Database
- log_prediction(prediction: dict) -> str  # returns inserted _id
- log_experiment(run: dict) -> str
- get_best_run(model_type: str) -> dict
- get_predictions_by_label(label: str, threshold: float) -> list[dict]
- build_indexes() -> None   # call on startup; index on timestamp, comment_hash, model_version

Use motor (async) for FastAPI endpoints, pymongo (sync) for training scripts.
"""
```

---

### `src/inference.py`

**Purpose:** Reusable inference class — used by API, notebooks, and batch jobs.

```python
"""
inference.py

class ToxicInferenceEngine:
    '''
    Loads all three models + thresholds from disk/MongoDB.
    Provides a single predict() interface regardless of which backend is used.
    '''
    def __init__(
        self,
        model_type: Literal['distilbert', 'bert_keras', 'baseline', 'ensemble'] = 'ensemble',
        threshold_path: str | None = None,
        device: str = 'auto'
    ):
        ...

    def predict(
        self,
        texts: str | list[str],
        return_probs: bool = False,
        log_to_mongo: bool = True
    ) -> list[dict]:
        '''
        Returns list of dicts, one per input text:
        {
          "text": str,
          "predictions": {"toxic": bool, "severe_toxic": bool, ...},
          "probabilities": {"toxic": float, ...},   # if return_probs=True
          "is_any_toxic": bool
        }
        '''
        ...

    def update_threshold(self, label: str, threshold: float) -> None:
        # Update in-memory threshold and persist to thresholds.json
        ...

    def batch_predict_csv(self, csv_path: str, output_path: str) -> pd.DataFrame:
        # Read CSV, run inference, write results CSV
        ...

Threshold defaults (from your analysis):
{
  "toxic":         0.5,
  "severe_toxic":  0.5,
  "obscene":       0.5,
  "threat":        0.35,   # lower threshold for rare but high-stakes label
  "insult":        0.5,
  "identity_hate": 0.4
}
"""
```

---

### `src/evaluate.py`

**Purpose:** Generate all evaluation plots and metrics.

```python
"""
evaluate.py

Functions to implement:

1. plot_roc_curves(y_true, y_prob, labels, save_path)
   - One curve per label + macro average
   - Annotate AUC in legend
   - Compare baseline vs fine-tuned on same plot

2. plot_confusion_matrices(y_true, y_pred, labels, save_path)
   - 2x3 grid, one per label
   - Normalized (show percentages)

3. plot_threshold_analysis(y_true, y_prob, label, save_path)
   - Sweep threshold 0.1 to 0.9
   - Plot precision, recall, F1 vs threshold
   - Mark optimal threshold (best F1)

4. generate_report(val_df, y_true, y_prob, model_name) -> pd.DataFrame
   - Per-label: ROC-AUC, F1, Precision, Recall, support
   - Macro averages
   - Save as CSV and print as formatted table

5. compare_models(baseline_metrics, finetuned_metrics) -> None
   - Bar chart: baseline vs fine-tuned per label
   - Highlight threat label improvement

Run as: python -m src.evaluate --model_type ensemble
"""
```

---

### `src/api.py`

**Purpose:** FastAPI app exposing the inference engine.

```python
"""
api.py

Endpoints:

POST /predict
  Body: {"text": "comment here", "return_probs": false}
  Response: {predictions: dict, probabilities: dict | null, is_any_toxic: bool, latency_ms: float}

POST /predict/batch
  Body: {"texts": ["comment1", "comment2", ...]}
  Response: list of predict responses

GET /health
  Response: {status: "ok", model_version: str, mongo: "connected" | "error"}

GET /experiments
  Query params: model_type, limit (default 10)
  Response: list of experiment runs from MongoDB

GET /thresholds
  Response: current per-label thresholds

PATCH /thresholds
  Body: {"label": "threat", "threshold": 0.3}
  Response: updated thresholds dict

Startup:
- Load ToxicInferenceEngine (ensemble by default)
- Call mongo_client.build_indexes()
- Log startup event to MongoDB

Use lifespan context manager (FastAPI 0.110+ pattern, not deprecated on_event).
Use motor for all MongoDB calls inside endpoints (async).
Add CORS middleware for local dev.
"""
```

---

### `docker-compose.yml`

```yaml
version: "3.9"
services:
  mongo:
    image: mongo:7
    ports:
      - "27017:27017"
    volumes:
      - mongo_data:/data/db
    environment:
      MONGO_INITDB_DATABASE: toxic_classifier

  api:
    build: .
    ports:
      - "8000:8000"
    env_file: .env
    depends_on:
      - mongo
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    command: uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

volumes:
  mongo_data:
```

---

## Build Order

Tell your AI coding assistant to build in this exact order — each step depends on the previous:

1. **Scaffold** — create the full repo structure, empty files, `.gitignore`, `.env.example`
2. **`config.py`** — settings class first, everything imports from here
3. **`mongo_client.py`** — set up DB before anything tries to log
4. **`data_pipeline.py`** — get clean parquet files before training
5. **`train_baseline.py`** — fastest to train, establishes benchmark
6. **`train_pytorch.py`** — main DistilBERT fine-tune
7. **`train_keras.py`** — BERT/Keras variant
8. **`ensemble.py`** — combine all three
9. **`evaluate.py`** — generate plots and reports
10. **`inference.py`** — unified inference class
11. **`api.py`** — serving layer last
12. **`tests/`** — unit tests for pipeline, inference, and API

---

## Prompts to Use With Your AI Assistant

**Starting prompt:**
```
I have a project spec in this file. Build it module by module starting with step 1 (repo scaffold). After each file, stop and wait for me to confirm before moving to the next. Ask if anything in the spec is ambiguous before writing code.
```

**Per-module prompt template:**
```
Now build src/{module_name}.py exactly as specced. Follow the class/function signatures in the spec. Use loguru for logging, pydantic for data validation, and import from src.config import settings for all config values.
```

**After training:**
```
The DistilBERT model finished training. Macro ROC-AUC is {X}. Now run evaluate.py to generate ROC curves and threshold analysis plots for all 6 labels.
```

---

## Key Design Decisions to Communicate

- **BCEWithLogitsLoss** not `BCELoss` — numerically more stable, expects raw logits
- **Per-label thresholds** not a global 0.5 — threat uses 0.35 because false negatives are worse than false positives
- **CLS token pooling** not mean pooling — simpler and works well for DistilBERT classification
- **pos_weight in BCEWithLogitsLoss** — set to `(num_negative / num_positive)` per label to handle class imbalance
- **Motor (async) for FastAPI, PyMongo (sync) for training** — don't mix them
- **Parquet not CSV** for processed data — 10x smaller, typed columns, faster reads

---

## Expected Benchmark Results

| Label | Baseline AUC | Fine-tuned AUC | Baseline F1 | Fine-tuned F1 |
|-------|-------------|----------------|-------------|---------------|
| toxic | 0.968 | 0.987 | 0.72 | 0.80 |
| severe_toxic | 0.982 | 0.991 | 0.41 | 0.55 |
| obscene | 0.987 | 0.994 | 0.74 | 0.82 |
| threat | 0.913 | 0.972 | 0.31 | 0.57 |
| insult | 0.961 | 0.984 | 0.68 | 0.77 |
| identity_hate | 0.925 | 0.969 | 0.39 | 0.51 |
| **macro** | **0.941** | **0.987** | — | — |
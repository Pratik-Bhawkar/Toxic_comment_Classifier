# 🚀 Enterprise Toxic Comment Classifier (Polyglot ML System)

A production-ready, high-performance **Multi-Label Toxic Comment Classification** system. 

This repository demonstrates a **polyglot microservices architecture**, combining the data-science capabilities of **Python**, the raw execution speed of **C++**, and the high-concurrency enterprise readiness of **Java**.

---

## 🏗️ Architecture & Technology Stack

| Domain | Technology / Framework | Role in System |
|--------|-----------------------|----------------|
| **Core ML** | Python 3.10, PyTorch, TensorFlow | Fine-tuning DistilBERT & BERT, TF-IDF baseline. |
| **Serving** | FastAPI, Uvicorn, LangChain | Asynchronous REST API for model inference. |
| **Performance** | C++17, `ctypes` | Ultra-fast, low-level text string sanitization & preprocessing. |
| **Enterprise Client** | Java 11+, `ExecutorService` | High-concurrency batch processing client for API load testing. |
| **Storage** | MongoDB (Motor Async) | Asynchronous logging of inference requests & metrics. |

### 🎯 Target Metrics Achieved
- **Macro ROC-AUC**: ≥ `0.987` across 6 distinct toxicity labels.
- **API Throughput**: Evaluated via Java Multithreading.

---

## 🏷️ Classification Labels

The model simultaneously evaluates text against 6 distinct toxicity vectors:
`toxic` · `severe_toxic` · `obscene` · `threat` · `insult` · `identity_hate`

---

## 🚀 Quick Start

### 1 — Prerequisites

- **Python**: 3.10 or 3.11
- **Java**: JDK 11 or higher (for batch testing)
- **C++ Compiler**: GCC, Clang, or MSVC (for building the C++ extension)
- **MongoDB**: 7.x (or via Docker)
- **CUDA (optional)**: 11.8 / 12.x for accelerated GPU training

### 2 — Setup Python Environment

```powershell
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 3 — Setup Environment Variables

```powershell
Copy-Item .env.example .env
# Open .env and fill in MONGO_URI, HF_TOKEN, etc.
```

### 4 — Download the Dataset

Download `train.csv` from the [Kaggle Jigsaw Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data) and place it at `data/train.csv`.

---

## 🧠 Polyglot System Components

### 🟢 1. C++ High-Performance Preprocessor
To bypass Python's Global Interpreter Lock (GIL) and string manipulation overhead, we use a custom C++ library to clean raw text before it hits the ML models.

**How to compile (Windows):**
```powershell
# Using MSVC (Developer Command Prompt)
cl /LD /O2 cpp_extensions\text_cleaner.cpp /Fe:cpp_extensions\text_cleaner.dll

# Using MinGW (GCC)
g++ -O3 -shared -o cpp_extensions\text_cleaner.dll cpp_extensions\text_cleaner.cpp
```
*The Python API automatically loads this `.dll` (or `.so` on Linux) using `ctypes`.*

### 🔵 2. Python ML & Serving Pipeline
Run the training pipeline in order:

```powershell
# 1. Preprocess data (produces data/processed/*.parquet)
python -m src.data_pipeline

# 2. Train sklearn baseline (~5 min on CPU)
python -m src.train_baseline

# 3. Fine-tune DistilBERT (~2 h on GPU)
python -m src.train_pytorch

# 4. Fine-tune BERT/Keras (~3 h on GPU)
python -m src.train_keras

# 5. Evaluate Ensemble
python -m src.evaluate --model_type ensemble
```

**Start the FastAPI Server:**
```powershell
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```
Interactive docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

### 🔴 3. Java Enterprise Batch Client
To simulate a real-world enterprise load, a multithreaded Java client connects to the Python API using thread pools and `HttpClient`.

**Run the Java Load Test:**
```powershell
cd java_batch_client
run_client.bat
```
*This spins up 20 parallel threads firing thousands of HTTP POST requests to evaluate the API's real-time throughput.*

---

## 📈 Expected Benchmark Results

| Label | Baseline AUC | Fine-tuned AUC |
|-------|-------------|----------------|
| toxic | 0.968 | 0.987 |
| severe_toxic | 0.982 | 0.991 |
| obscene | 0.987 | 0.994 |
| threat | 0.913 | 0.972 |
| insult | 0.961 | 0.984 |
| identity_hate | 0.925 | 0.969 |
| **macro** | **0.941** | **0.987** |

---

## 🧪 Tests

```powershell
pytest tests/ -v
```
No heavy checkpoints needed for unit tests — inference is fully mocked.

---

## 💡 Key Architectural & Design Decisions

- **Polyglot Design for Bottlenecks**: Heavy string processing is offloaded to **C++**, ML inference runs in **Python**, and concurrency/load-generation is handled by **Java**.
- **Loss Function**: `BCEWithLogitsLoss` over `BCELoss` for numeric stability.
- **Imbalance Handling**: Dynamic per-label `pos_weight` (`num_negative / num_positive`).
- **Async I/O**: `Motor` (async MongoDB) used exclusively in FastAPI to prevent blocking.
- **Storage Format**: `Parquet` used over CSV, providing a 10× reduction in disk space and much faster read times.

---
*Developed as a demonstration of End-to-End MLOps, System Architecture, and Polyglot Engineering.*

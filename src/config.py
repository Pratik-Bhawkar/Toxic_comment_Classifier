"""
config.py

Central configuration — reads from .env.
All other modules import from here, never from os.environ directly.
"""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "toxic_classifier"
    hf_token: str | None = None
    model_path: Path = Path("./models/distilbert")
    keras_model_path: Path = Path("./models/bert_keras")
    sklearn_model_path: Path = Path("./models/sklearn_baseline/model.joblib")
    threshold_config: Path = Path("./models/thresholds.json")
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
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
    ]

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
LABELS = settings.labels

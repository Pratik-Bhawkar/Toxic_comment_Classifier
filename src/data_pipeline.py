"""
data_pipeline.py

Steps:
1. Load data/train.csv with pandas
2. Clean text (lowercase, strip HTML, remove excessive whitespace / URLs)
3. Optional LangChain SequentialChain for language detection + intent summary
4. Stratified multi-label 80/10/10 split (iterative-stratification or sklearn fallback)
5. Save train/val/test to data/processed/ as parquet
6. Print class distribution per label
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from src.config import settings, LABELS

# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

try:
    from bs4 import BeautifulSoup  # type: ignore

    _BS4_AVAILABLE = True
except ImportError:
    _BS4_AVAILABLE = False
    logger.warning("beautifulsoup4 not installed; falling back to regex HTML stripping.")


def clean_text(text: str) -> str:
    """
    Lowercase, strip HTML, remove URLs, collapse whitespace.

    Args:
        text: Raw comment string.

    Returns:
        Cleaned string ready for tokenisation.
    """
    if not isinstance(text, str):
        text = str(text)

    # Remove HTML tags
    if _BS4_AVAILABLE:
        text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    else:
        text = re.sub(r"<[^>]+>", " ", text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Collapse repeated newlines / whitespace
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r" {2,}", " ", text)

    return text.strip()


# ---------------------------------------------------------------------------
# LangChain preprocessing chain (optional)
# ---------------------------------------------------------------------------


def build_langchain_preprocessor():
    """
    Build a LangChain SequentialChain that:
      - Step 1: Detects the comment language (returns ISO 639-1 code).
      - Step 2: Generates a one-sentence neutral intent summary.

    Returns None and logs a warning if LangChain / an LLM is unavailable.
    """
    try:
        from langchain.chains import LLMChain, SequentialChain  # type: ignore
        from langchain.prompts import PromptTemplate  # type: ignore
        from langchain_community.llms import FakeListLLM  # type: ignore

        # Use a stub LLM so the chain can be tested without an API key.
        # Replace with ChatOpenAI / ChatAnthropic etc. when you have a key.
        stub_llm = FakeListLLM(responses=["en", "The user expresses an opinion."])

        lang_prompt = PromptTemplate(
            input_variables=["comment"],
            template=(
                "Detect the language of this comment. "
                "Reply with only the ISO 639-1 code.\n\nComment: {comment}"
            ),
        )

        intent_prompt = PromptTemplate(
            input_variables=["comment"],
            template=(
                "In one sentence, what is the core intent of this comment? "
                "Be neutral.\n\nComment: {comment}"
            ),
        )

        lang_chain = LLMChain(
            llm=stub_llm, prompt=lang_prompt, output_key="language"
        )
        intent_chain = LLMChain(
            llm=stub_llm, prompt=intent_prompt, output_key="intent_summary"
        )

        chain = SequentialChain(
            chains=[lang_chain, intent_chain],
            input_variables=["comment"],
            output_variables=["language", "intent_summary"],
            verbose=False,
        )
        logger.info("LangChain preprocessor ready (using stub LLM).")
        return chain
    except Exception as exc:
        logger.warning(f"LangChain preprocessor unavailable: {exc}. Skipping LLM steps.")
        return None


def _apply_langchain(df: pd.DataFrame, chain) -> pd.DataFrame:
    """
    Run the LangChain chain on each row and add 'language' and 'intent_summary' columns.
    Falls back gracefully on any error.
    """
    languages: list[str] = []
    intents: list[str] = []

    for text in tqdm(df["comment_text"], desc="LangChain processing"):
        try:
            result = chain({"comment": text[:512]})  # truncate to save tokens
            languages.append(result.get("language", "unknown").strip())
            intents.append(result.get("intent_summary", "").strip())
        except Exception as exc:
            logger.debug(f"LangChain row error: {exc}")
            languages.append("unknown")
            intents.append("")

    df = df.copy()
    df["language"] = languages
    df["intent_summary"] = intents
    return df


# ---------------------------------------------------------------------------
# Multi-label stratified split
# ---------------------------------------------------------------------------


def _stratified_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    80 / 10 / 10 multi-label stratified split.

    Tries iterative-stratification first; falls back to a reproducible
    random split if the package is not installed.
    """
    y = df[LABELS].values
    indices = np.arange(len(df))

    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit  # type: ignore

        # First split: 80 train / 20 temp
        splitter1 = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=0.20, random_state=settings.seed
        )
        train_idx, temp_idx = next(splitter1.split(indices, y))

        # Second split: 50/50 on the 20% temp → 10 val / 10 test
        splitter2 = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=0.50, random_state=settings.seed
        )
        val_idx, test_idx = next(
            splitter2.split(temp_idx, y[temp_idx])
        )
        val_idx = temp_idx[val_idx]
        test_idx = temp_idx[test_idx]

        logger.info("Used iterative-stratification for multi-label split.")
    except ImportError:
        logger.warning(
            "iterative-stratification not installed. "
            "Using random split (less ideal for imbalanced labels)."
        )
        rng = np.random.default_rng(settings.seed)
        rng.shuffle(indices)
        n = len(indices)
        train_idx = indices[: int(0.8 * n)]
        val_idx = indices[int(0.8 * n) : int(0.9 * n)]
        test_idx = indices[int(0.9 * n) :]

    return df.iloc[train_idx].reset_index(drop=True), \
           df.iloc[val_idx].reset_index(drop=True), \
           df.iloc[test_idx].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    csv_path: str = "data/train.csv",
    use_langchain: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full preprocessing pipeline.

    Args:
        csv_path:      Path to the raw Kaggle train.csv.
        use_langchain: Whether to run the LangChain language-detection /
                       intent-summary step (requires an LLM API key in .env).

    Returns:
        (train_df, val_df, test_df) — also saved to data/processed/ as parquet.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Please download train.csv from the Kaggle Jigsaw challenge and place it there."
        )

    logger.info(f"Loading dataset from {csv_path} …")
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df):,} rows with columns: {list(df.columns)}")

    # --- Clean text ---
    logger.info("Cleaning text …")
    df["comment_text"] = df["comment_text"].apply(clean_text)

    # --- Optional LangChain step ---
    if use_langchain:
        chain = build_langchain_preprocessor()
        if chain is not None:
            df = _apply_langchain(df, chain)
        else:
            df["language"] = "unknown"
            df["intent_summary"] = ""
    else:
        df["language"] = "unknown"
        df["intent_summary"] = ""

    # --- Class distribution ---
    logger.info("Class distribution (% positive):")
    for label in LABELS:
        pct = df[label].mean() * 100
        logger.info(f"  {label:<15}: {pct:.2f}%")

    # --- Stratified split ---
    logger.info("Splitting dataset …")
    train_df, val_df, test_df = _stratified_split(df)
    logger.info(
        f"Split sizes — train: {len(train_df):,}  val: {len(val_df):,}  test: {len(test_df):,}"
    )

    # --- Save as parquet ---
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(out_dir / "train_clean.parquet", index=False)
    val_df.to_parquet(out_dir / "val_clean.parquet", index=False)
    test_df.to_parquet(out_dir / "test_clean.parquet", index=False)
    logger.success(f"Saved parquet files to {out_dir}/")

    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run data pipeline")
    parser.add_argument("--csv", default="data/train.csv", help="Path to raw train.csv")
    parser.add_argument(
        "--use-langchain",
        action="store_true",
        help="Enable LangChain language detection and intent summary",
    )
    args = parser.parse_args()

    run_pipeline(csv_path=args.csv, use_langchain=args.use_langchain)

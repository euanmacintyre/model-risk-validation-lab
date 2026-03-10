"""Ingestion utilities for the UCI Default of Credit Card Clients dataset.

This module adds an optional real-data path alongside the existing synthetic
generator. It fetches UCI dataset id 350 using `ucimlrepo`, combines features
and target, performs light cleaning, and saves:
- a clean raw copy in `data/raw/`
- a modelling-ready copy in `data/processed/`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_DATASET_ID = 350
DEFAULT_RAW_OUTPUT_PATH = Path("data/raw/uci_credit_card_default_clean_raw.csv")
DEFAULT_PROCESSED_OUTPUT_PATH = Path("data/processed/uci_credit_card_default_modelling.csv")


def fetch_raw_default_credit_data(dataset_id: int = DEFAULT_DATASET_ID) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch raw feature and target tables from UCI via ucimlrepo."""

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise ImportError(
            "Missing dependency 'ucimlrepo'. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    print(f"[data_ingestion] Fetching UCI dataset id {dataset_id}...")
    dataset = fetch_ucirepo(id=dataset_id)

    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()
    if isinstance(targets, pd.Series):
        targets = targets.to_frame()

    print(
        "[data_ingestion] Fetch complete. "
        f"features_shape={features.shape}, target_shape={targets.shape}"
    )
    return features, targets


def combine_features_and_target(features: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """Combine feature and target tables into a single dataframe."""

    if target.shape[1] != 1:
        raise ValueError(
            f"Expected one target column, found {target.shape[1]}. "
            "Please pass a single target column dataframe."
        )

    combined = pd.concat(
        [features.reset_index(drop=True), target.reset_index(drop=True)],
        axis=1,
    )
    print(f"[data_ingestion] Combined dataframe shape={combined.shape}")
    return combined


def clean_credit_default_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Apply minimal cleaning for a clean raw dataset copy.

    Steps:
    - rename target column to `default_flag`
    - drop `ID` column if present
    - drop rows with missing target
    - cast target to integer
    """

    cleaned = data.copy()

    target_candidates = [
        "default payment next month",
        "Y",
        "default_flag",
    ]
    target_column = next((column for column in target_candidates if column in cleaned.columns), None)
    if target_column is None:
        target_column = cleaned.columns[-1]
        print(
            "[data_ingestion] Target column not in expected list; "
            f"falling back to last column '{target_column}'."
        )

    cleaned = cleaned.rename(columns={target_column: "default_flag"})
    if "ID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["ID"])
        print("[data_ingestion] Dropped ID column.")

    cleaned["default_flag"] = pd.to_numeric(cleaned["default_flag"], errors="coerce")
    before_rows = len(cleaned)
    cleaned = cleaned.dropna(subset=["default_flag"]).reset_index(drop=True)
    dropped_rows = before_rows - len(cleaned)
    if dropped_rows > 0:
        print(f"[data_ingestion] Dropped {dropped_rows} rows with missing target.")

    cleaned["default_flag"] = cleaned["default_flag"].astype(int)
    print(f"[data_ingestion] Clean raw dataframe shape={cleaned.shape}")
    return cleaned


def prepare_modelling_dataframe(clean_raw_data: pd.DataFrame) -> pd.DataFrame:
    """Create a modelling-ready dataframe from the clean raw dataframe.

    This applies conservative preparation only:
    - normalize column names to snake_case
    - coerce all columns to numeric
    - drop rows with missing values
    """

    modelling = clean_raw_data.copy()
    modelling.columns = [_to_snake_case(column) for column in modelling.columns]

    for column in modelling.columns:
        modelling[column] = pd.to_numeric(modelling[column], errors="coerce")

    before_rows = len(modelling)
    modelling = modelling.dropna().reset_index(drop=True)
    dropped_rows = before_rows - len(modelling)
    if dropped_rows > 0:
        print(f"[data_ingestion] Dropped {dropped_rows} rows with missing values for modelling copy.")

    modelling["default_flag"] = modelling["default_flag"].astype(int)
    print(f"[data_ingestion] Modelling dataframe shape={modelling.shape}")
    return modelling


def save_dataframe(data: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a dataframe to CSV and return the output path."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination, index=False)
    print(f"[data_ingestion] Saved file: {destination}")
    return destination


def ingest_uci_default_credit_data(
    dataset_id: int = DEFAULT_DATASET_ID,
    raw_output_path: str | Path = DEFAULT_RAW_OUTPUT_PATH,
    processed_output_path: str | Path = DEFAULT_PROCESSED_OUTPUT_PATH,
) -> pd.DataFrame:
    """Fetch, clean, save, and return the UCI credit default dataframe.

    Returns:
        Modelling-ready dataframe with target column named `default_flag`.
    """

    features, target = fetch_raw_default_credit_data(dataset_id=dataset_id)
    combined = combine_features_and_target(features, target)
    clean_raw = clean_credit_default_dataframe(combined)
    save_dataframe(clean_raw, raw_output_path)

    modelling_ready = prepare_modelling_dataframe(clean_raw)
    save_dataframe(modelling_ready, processed_output_path)

    print("[data_ingestion] Ingestion finished successfully.")
    return modelling_ready


def _to_snake_case(name: str) -> str:
    """Convert column names to simple snake_case."""

    normalized = name.strip().lower()
    for character in [" ", "-", "/", "(", ")", "."]:
        normalized = normalized.replace(character, "_")
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_")


def main() -> None:
    """Run UCI ingestion from the command line."""

    parser = argparse.ArgumentParser(
        description="Fetch and clean UCI Default of Credit Card Clients dataset (id 350)."
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        default=DEFAULT_DATASET_ID,
        help=f"UCI dataset id (default: {DEFAULT_DATASET_ID}).",
    )
    parser.add_argument(
        "--raw-output",
        type=str,
        default=str(DEFAULT_RAW_OUTPUT_PATH),
        help="Path for clean raw CSV output.",
    )
    parser.add_argument(
        "--processed-output",
        type=str,
        default=str(DEFAULT_PROCESSED_OUTPUT_PATH),
        help="Path for modelling-ready CSV output.",
    )
    args = parser.parse_args()

    dataframe = ingest_uci_default_credit_data(
        dataset_id=args.dataset_id,
        raw_output_path=args.raw_output,
        processed_output_path=args.processed_output,
    )
    print(f"[data_ingestion] Final dataframe shape: {dataframe.shape}")
    print(f"[data_ingestion] Columns: {list(dataframe.columns)}")


if __name__ == "__main__":
    main()

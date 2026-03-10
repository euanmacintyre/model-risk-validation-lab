"""Tests for real-data champion model training workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import model_risk_validation_lab.train_model as train_model


def _build_sample_uci_style_data(n_rows: int = 300, random_state: int = 7) -> pd.DataFrame:
    """Create a small UCI-like frame for offline training tests."""

    rng = np.random.default_rng(random_state)
    data = pd.DataFrame(
        {
            "limit_bal": rng.integers(10_000, 250_000, size=n_rows),
            "sex": rng.integers(1, 3, size=n_rows),
            "education": rng.integers(1, 5, size=n_rows),
            "marriage": rng.integers(1, 4, size=n_rows),
            "age": rng.integers(21, 70, size=n_rows),
            "pay_0": rng.integers(-2, 4, size=n_rows),
            "pay_2": rng.integers(-2, 4, size=n_rows),
            "pay_3": rng.integers(-2, 4, size=n_rows),
            "pay_4": rng.integers(-2, 4, size=n_rows),
            "pay_5": rng.integers(-2, 4, size=n_rows),
            "pay_6": rng.integers(-2, 4, size=n_rows),
            "bill_amt1": rng.integers(0, 120_000, size=n_rows),
            "bill_amt2": rng.integers(0, 120_000, size=n_rows),
            "bill_amt3": rng.integers(0, 120_000, size=n_rows),
            "bill_amt4": rng.integers(0, 120_000, size=n_rows),
            "bill_amt5": rng.integers(0, 120_000, size=n_rows),
            "bill_amt6": rng.integers(0, 120_000, size=n_rows),
            "pay_amt1": rng.integers(0, 60_000, size=n_rows),
            "pay_amt2": rng.integers(0, 60_000, size=n_rows),
            "pay_amt3": rng.integers(0, 60_000, size=n_rows),
            "pay_amt4": rng.integers(0, 60_000, size=n_rows),
            "pay_amt5": rng.integers(0, 60_000, size=n_rows),
            "pay_amt6": rng.integers(0, 60_000, size=n_rows),
            "default_flag": rng.binomial(1, 0.25, size=n_rows),
        }
    )
    return data


def test_load_or_ingest_reads_existing_processed_file(tmp_path: Path) -> None:
    """Existing processed data should be loaded directly."""

    dataset = _build_sample_uci_style_data(n_rows=120)
    processed_path = tmp_path / "existing_processed.csv"
    dataset.to_csv(processed_path, index=False)

    loaded = train_model.load_or_ingest_processed_dataset(processed_data_path=processed_path)

    assert loaded.shape == dataset.shape
    assert "default_flag" in loaded.columns


def test_load_or_ingest_calls_ingestion_when_missing(tmp_path: Path, monkeypatch) -> None:
    """Missing processed data should trigger ingestion path."""

    expected_data = _build_sample_uci_style_data(n_rows=100)
    missing_path = tmp_path / "missing_processed.csv"
    call_state = {"called": False}

    def _fake_ingest(
        dataset_id: int = 350,
        raw_output_path: str | Path = "unused_raw.csv",
        processed_output_path: str | Path = "unused_processed.csv",
    ) -> pd.DataFrame:
        del dataset_id, raw_output_path
        call_state["called"] = True
        output_path = Path(processed_output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        expected_data.to_csv(output_path, index=False)
        return expected_data

    monkeypatch.setattr(train_model, "ingest_uci_default_credit_data", _fake_ingest)

    loaded = train_model.load_or_ingest_processed_dataset(processed_data_path=missing_path)

    assert call_state["called"] is True
    assert missing_path.exists()
    assert loaded.shape == expected_data.shape


def test_run_training_saves_model_and_metrics(tmp_path: Path) -> None:
    """Training workflow should create model artefact and metrics JSON."""

    dataset = _build_sample_uci_style_data(n_rows=400, random_state=11)
    processed_path = tmp_path / "uci_processed.csv"
    model_path = tmp_path / "model.pkl"
    metrics_path = tmp_path / "metrics.json"
    dataset.to_csv(processed_path, index=False)

    metrics = train_model.run_training(
        processed_data_path=processed_path,
        model_output_path=model_path,
        metrics_output_path=metrics_path,
        test_size=0.25,
        random_state=13,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["ks_statistic"] <= 1.0
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 2
    assert len(metrics["confusion_matrix"][0]) == 2

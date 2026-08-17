"""Unit tests for transaction ML models and serialization."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.models.anomaly.isolation_forest import IsolationForestAnomalyModel
from src.models.config import (
    IsolationForestConfig,
    LightGBMConfig,
    LogisticRegressionConfig,
    XGBoostConfig,
)
from src.models.dataset import DatasetLoader
from src.models.transaction_model.lightgbm_model import LightGBMTransactionModel
from src.models.transaction_model.logistic import LogisticRegressionModel
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel


@pytest.fixture(scope="module")
def prepared_data():
    """Load prepared dataset for dev_1k."""
    loader = DatasetLoader("data/datasets/dev_1k")
    return loader.load_and_preprocess()


def test_logistic_regression_fit_predict_save_load(prepared_data, tmp_path):
    """Test LogisticRegressionModel fit, score output, and serialization."""
    model = LogisticRegressionModel(LogisticRegressionConfig(random_state=42))
    model.fit(prepared_data.train.X, prepared_data.train.y)

    scores = model.predict_score(prepared_data.val.X)
    assert len(scores) == len(prepared_data.val.X)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Feature importance
    imp_df = model.get_feature_importance()
    assert imp_df is not None
    assert len(imp_df) == len(prepared_data.feature_names)

    # Serialization
    out_dir = model.save(tmp_path)
    loaded_model = LogisticRegressionModel.load(out_dir)
    loaded_scores = loaded_model.predict_score(prepared_data.val.X)

    np.testing.assert_allclose(scores, loaded_scores, atol=1e-5)


def test_xgboost_fit_predict_save_load(prepared_data, tmp_path):
    """Test XGBoostTransactionModel fit, early stopping, and serialization."""
    model = XGBoostTransactionModel(XGBoostConfig(n_estimators=50, random_state=42))
    model.fit(
        prepared_data.train.X,
        prepared_data.train.y,
        eval_set=(prepared_data.val.X, prepared_data.val.y),
    )

    scores = model.predict_score(prepared_data.val.X)
    assert len(scores) == len(prepared_data.val.X)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Feature importance
    imp_df = model.get_feature_importance()
    assert imp_df is not None
    assert len(imp_df) == len(prepared_data.feature_names)

    # Serialization
    out_dir = model.save(tmp_path)
    loaded_model = XGBoostTransactionModel.load(out_dir)
    loaded_scores = loaded_model.predict_score(prepared_data.val.X)

    np.testing.assert_allclose(scores, loaded_scores, atol=1e-5)


def test_lightgbm_fit_predict_save_load(prepared_data, tmp_path):
    """Test LightGBMTransactionModel fit and serialization."""
    model = LightGBMTransactionModel(LightGBMConfig(n_estimators=50, random_state=42))
    model.fit(prepared_data.train.X, prepared_data.train.y)

    scores = model.predict_score(prepared_data.val.X)
    assert len(scores) == len(prepared_data.val.X)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Feature importance
    imp_df = model.get_feature_importance()
    assert imp_df is not None
    assert len(imp_df) == len(prepared_data.feature_names)

    # Serialization
    out_dir = model.save(tmp_path)
    loaded_model = LightGBMTransactionModel.load(out_dir)
    loaded_scores = loaded_model.predict_score(prepared_data.val.X)

    np.testing.assert_allclose(scores, loaded_scores, atol=1e-5)


def test_isolation_forest_label_free_fit_and_scores(prepared_data, tmp_path):
    """Test IsolationForestAnomalyModel label-free fit and normalized anomaly scores."""
    model = IsolationForestAnomalyModel(IsolationForestConfig(n_estimators=50, random_state=42))
    # Must fit on X only, without passing y
    model.fit(prepared_data.train.X)

    scores = model.predict_score(prepared_data.val.X)
    assert len(scores) == len(prepared_data.val.X)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Serialization
    out_dir = model.save(tmp_path)
    loaded_model = IsolationForestAnomalyModel.load(out_dir)
    loaded_scores = loaded_model.predict_score(prepared_data.val.X)

    np.testing.assert_allclose(scores, loaded_scores, atol=1e-5)


def test_model_feature_compatibility_check(prepared_data):
    """Verify that models raise an error when passed mismatched columns."""
    model = XGBoostTransactionModel()
    model.fit(prepared_data.train.X, prepared_data.train.y)

    # Drop one column to simulate incompatible schema
    bad_df = prepared_data.val.X.drop(columns=[prepared_data.feature_names[0]])
    with pytest.raises(ValueError, match="Feature matrix columns do not match model expectation"):
        model.predict_score(bad_df)

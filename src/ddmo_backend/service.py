from __future__ import annotations

import base64
import copy
import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ddmo import LS, RBF, Kriging, RandomForest, WeightedEnsemble
from ddmo.base import BaseSurrogateModel
from ddmo.metrics import mae, mape, mse, r2, rmse


@dataclass(frozen=True)
class ModelOption:
    key: str
    label: str


_DEFAULT_COMPOSITE_WEIGHTS = {
    "test_rmse": 0.30,
    "test_mae": 0.15,
    "test_r2": 0.20,
    "predicted_r2_test": 0.15,
    "train_r2": 0.05,
    "predicted_r2_train": 0.10,
    "generalization_rmse_gap": 0.05,
}


def available_models() -> list[ModelOption]:
    return [
        ModelOption("ls", "LS (Polynomial Least Squares)"),
        ModelOption("rbf", "RBF (Radial Basis Function)"),
        ModelOption("kriging", "Kriging"),
        ModelOption("rf", "Random Forest"),
        ModelOption("ensemble", "Weighted Ensemble"),
    ]


def decode_uploaded_csv(contents: str) -> pd.DataFrame:
    if not contents:
        raise ValueError("No uploaded content was provided.")
    try:
        _, payload = contents.split(",", 1)
        raw = base64.b64decode(payload)
        return pd.read_csv(io.StringIO(raw.decode("utf-8")))
    except Exception as exc:  # pragma: no cover - exercised via Dash runtime
        raise ValueError("Could not parse uploaded CSV content.") from exc


def split_train_test(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1.")

    rng = np.random.default_rng(random_state)
    idx = np.arange(X.shape[0])
    rng.shuffle(idx)
    n_test = max(1, round(test_ratio * X.shape[0]))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    if train_idx.size == 0:
        raise ValueError("Training set is empty; reduce test_ratio.")

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _ensemble_members(params: dict) -> list[str]:
    members = params.get("ensemble_members", ["ls", "rbf", "kriging"])
    if not isinstance(members, (list, tuple)) or not members:
        raise ValueError("Select at least one ensemble member.")
    if any(member not in ("ls", "rbf", "kriging", "rf") for member in members):
        raise ValueError("Ensemble members must be LS, RBF, Kriging, or Random Forest.")
    if len(set(members)) != len(members):
        raise ValueError("Ensemble members must not contain duplicates.")
    return list(members)


def build_model(model_key: str, params: dict) -> BaseSurrogateModel:
    if model_key == "ls":
        return LS(
            degree=int(params.get("ls_degree", 2)),
            ridge=float(params.get("ls_ridge", 1e-6)),
            lasso=float(params.get("ls_lasso", 0.0)),
        )
    if model_key == "rbf":
        return RBF(
            kernel=str(params.get("rbf_kernel", "gaussian")),
            gamma=float(params.get("rbf_gamma", 1.0)),
            regularization=float(params.get("rbf_reg", 1e-10)),
        )
    if model_key == "kriging":
        return Kriging(
            p=float(params.get("kriging_p", 2.0)),
            nugget=float(params.get("kriging_nugget", 1e-10)),
            n_restarts=int(params.get("kriging_n_restarts", 5)),
        )
    if model_key == "rf":
        max_features = params.get("rf_max_features", "sqrt")
        return RandomForest(
            n_estimators=params.get("rf_n_estimators", 50),
            max_depth=params.get("rf_max_depth"),
            min_samples_split=params.get("rf_min_samples_split", 2),
            min_samples_leaf=params.get("rf_min_samples_leaf", 1),
            max_features=None if max_features == "all" else max_features,
            bootstrap=params.get("rf_bootstrap", True),
            random_state=params.get("random_state", 0),
        )
    if model_key == "ensemble":
        experts = [build_model(member, params) for member in _ensemble_members(params)]
        return WeightedEnsemble(experts=experts, weights="cv", n_folds=int(params.get("cv_folds", 5)))

    raise ValueError(f"Unsupported model key: {model_key}")


def evaluate_model(
    model: BaseSurrogateModel,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    model.fit(X_train, y_train)
    return _evaluate_fitted_model(model, X_train, y_train, X_test, y_test)


def _evaluate_fitted_model(
    model: BaseSurrogateModel,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)
    train_mean = float(np.mean(y_train))

    # External predicted R^2 for holdout data using the training-mean baseline.
    sse_test = float(np.sum((y_test - pred_test) ** 2))
    sst_test = float(np.sum((y_test - train_mean) ** 2))
    predicted_r2_test = 1.0 if sst_test == 0.0 and sse_test == 0.0 else (0.0 if sst_test == 0.0 else 1.0 - sse_test / sst_test)

    return {
        "model": model,
        "pred_train": pred_train,
        "pred_test": pred_test,
        "train_r2": float(r2(y_train, pred_train)),
        "test_r2": float(r2(y_test, pred_test)),
        "predicted_r2_test": float(predicted_r2_test),
        "train_mae": float(mae(y_train, pred_train)),
        "test_mae": float(mae(y_test, pred_test)),
        "train_mape": float(mape(y_train, pred_train)),
        "test_mape": float(mape(y_test, pred_test)),
        "train_rmse": float(rmse(y_train, pred_train)),
        "test_rmse": float(rmse(y_test, pred_test)),
        "train_mse": float(mse(y_train, pred_train)),
        "test_mse": float(mse(y_test, pred_test)),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
    }


def _predicted_r2_train_cv(
    model_key: str,
    params: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_folds: int = 5,
    random_state: int = 0,
    expert_predictions: dict[int, np.ndarray] | None = None,
) -> float:
    n_samples = X_train.shape[0]
    n_folds = min(max(2, n_folds), n_samples)
    if n_folds < 2:
        return float("nan")

    rng = np.random.default_rng(random_state)
    idx = np.arange(n_samples)
    rng.shuffle(idx)
    folds = np.array_split(idx, n_folds)

    y_oof = np.zeros(n_samples, dtype=float)
    for val_idx in folds:
        train_idx = np.setdiff1d(idx, val_idx)
        model = build_model(model_key, params)
        model.fit(X_train[train_idx], y_train[train_idx])
        y_oof[val_idx] = model.predict(X_train[val_idx])
        if expert_predictions is not None:
            if not isinstance(model, WeightedEnsemble):
                raise TypeError("Expert predictions require a weighted ensemble.")
            for expert_idx, predictions in expert_predictions.items():
                predictions[val_idx] = model.experts[expert_idx].predict(X_train[val_idx])

    return float(r2(y_train, y_oof))


def _normalized_penalty(values: list[float], *, higher_is_better: bool) -> list[float]:
    arr = np.asarray(values, dtype=float)
    min_v = float(np.nanmin(arr))
    max_v = float(np.nanmax(arr))
    if max_v == min_v:
        return [0.0] * len(values)

    scaled = (arr - min_v) / (max_v - min_v)
    if higher_is_better:
        scaled = 1.0 - scaled
    return [float(v) for v in scaled]


def _apply_composite_ranking(
    results: list[dict[str, float | int | str | np.ndarray]],
    metric_weights: dict[str, float] | None,
) -> None:
    weights = dict(_DEFAULT_COMPOSITE_WEIGHTS)
    if metric_weights:
        for key, value in metric_weights.items():
            if key in weights:
                weights[key] = max(0.0, float(value))

    weight_sum = sum(weights.values())
    if weight_sum <= 0.0:
        weights = dict(_DEFAULT_COMPOSITE_WEIGHTS)
        weight_sum = sum(weights.values())
    weights = {k: v / weight_sum for k, v in weights.items()}

    penalties: dict[str, list[float]] = {
        "test_rmse": _normalized_penalty([float(r["test_rmse"]) for r in results], higher_is_better=False),
        "test_mae": _normalized_penalty([float(r["test_mae"]) for r in results], higher_is_better=False),
        "test_r2": _normalized_penalty([float(r["test_r2"]) for r in results], higher_is_better=True),
        "predicted_r2_test": _normalized_penalty(
            [float(r["predicted_r2_test"]) for r in results], higher_is_better=True
        ),
        "train_r2": _normalized_penalty([float(r["train_r2"]) for r in results], higher_is_better=True),
        "predicted_r2_train": _normalized_penalty(
            [float(r["predicted_r2_train"]) for r in results], higher_is_better=True
        ),
        "generalization_rmse_gap": _normalized_penalty(
            [abs(float(r["generalization_rmse_gap"])) for r in results], higher_is_better=False
        ),
    }

    for i, row in enumerate(results):
        composite = 0.0
        for metric, weight in weights.items():
            composite += weight * penalties[metric][i]
        row["composite_score"] = float(composite)

    results.sort(
        key=lambda r: (
            float(r["composite_score"]),
            float(r["test_rmse"]),
            -float(r["test_r2"]),
        )
    )


def evaluate_models(
    model_keys: list[str],
    params: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    ranking_mode: str = "standard",
    metric_weights: dict[str, float] | None = None,
) -> list[dict[str, float | int | str | np.ndarray]]:
    if not model_keys:
        raise ValueError("Please select at least one model.")

    members = _ensemble_members(params) if "ensemble" in model_keys else []
    shared_experts = {key: i for i, key in enumerate(members) if key in model_keys}

    ensemble: WeightedEnsemble | None = None
    ensemble_out = None
    expert_predictions: dict[int, np.ndarray] = {}
    if "ensemble" in model_keys and shared_experts:
        candidate = build_model("ensemble", params)
        if not isinstance(candidate, WeightedEnsemble):
            raise TypeError("The ensemble model must be a weighted ensemble.")
        ensemble = candidate
        ensemble_out = evaluate_model(ensemble, X_train, y_train, X_test, y_test)
        expert_predictions = {
            i: np.empty(len(y_train), dtype=float) for i in shared_experts.values()
        }
        ensemble_out["predicted_r2_train"] = _predicted_r2_train_cv(
            "ensemble", params, X_train, y_train,
            n_folds=int(params.get("cv_folds", 5)),
            random_state=int(params.get("random_state", 0)),
            expert_predictions=expert_predictions,
        )

    results: list[dict[str, Any]] = []
    for model_key in model_keys:
        if model_key == "ensemble" and ensemble_out is not None:
            out = copy.deepcopy(ensemble_out)
        elif ensemble is not None and model_key in shared_experts:
            i = shared_experts[model_key]
            model = copy.deepcopy(ensemble.experts[i])
            out = _evaluate_fitted_model(model, X_train, y_train, X_test, y_test)
            out["predicted_r2_train"] = (
                float(r2(y_train, expert_predictions[i]))
                if len(y_train) >= 2 else float("nan")
            )
        else:
            model = build_model(model_key, params)
            out = evaluate_model(model, X_train, y_train, X_test, y_test)
            out["predicted_r2_train"] = _predicted_r2_train_cv(
                model_key,
                params,
                X_train,
                y_train,
                n_folds=int(params.get("cv_folds", 5)),
                random_state=int(params.get("random_state", 0)),
            )
        out["model_key"] = model_key
        out["generalization_rmse_gap"] = float(out["test_rmse"] - out["train_rmse"])
        out["generalization_r2_gap"] = float(out["train_r2"] - out["test_r2"])
        results.append(out)

    if ranking_mode == "weighted_composite":
        _apply_composite_ranking(results, metric_weights)
    else:
        # Standard ranking: prefer lower test RMSE/MAE and higher test/predicted R^2.
        results.sort(
            key=lambda r: (
                float(r["test_rmse"]),
                float(r["test_mae"]),
                -float(r["test_r2"]),
                -float(r["predicted_r2_test"]),
                abs(float(r["generalization_rmse_gap"])),
            )
        )

    for rank, row in enumerate(results, start=1):
        row["rank"] = rank
    return results

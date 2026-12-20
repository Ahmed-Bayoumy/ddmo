import numpy as np
import pytest

pytest.importorskip("pandas")

from ddmo import Kriging
from ddmo_backend import service


@pytest.mark.parametrize("lasso", [0.0, 0.3])
@pytest.mark.parametrize("optimize_theta", [False, True])
@pytest.mark.parametrize("folds", [3, 5])
def test_ensemble_reuses_matching_experts_without_changing_results(monkeypatch, lasso, optimize_theta, folds):
    class CountingKriging(Kriging):
        fits = 0

        def __init__(self, **kwargs):
            kwargs.pop("n_restarts")
            super().__init__(theta=None if optimize_theta else 0.4, n_restarts=0, **kwargs)

        def fit(self, X, y):
            type(self).fits += 1
            return super().fit(X, y)

    monkeypatch.setattr(service, "Kriging", CountingKriging)
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, (35, 2))
    y = np.sin(X[:, 0] * 2) + X[:, 1] ** 2
    X_train, X_test, y_train, y_test = service.split_train_test(X, y, 0.2, 13)
    params = {"random_state": 13, "ls_lasso": lasso, "cv_folds": folds}
    keys = ["kriging", "ls", "ensemble", "rbf"]

    expected = {}
    for key in keys:
        result = service.evaluate_model(
            service.build_model(key, params), X_train, y_train, X_test, y_test
        )
        result["predicted_r2_train"] = service._predicted_r2_train_cv(
            key, params, X_train, y_train, n_folds=folds, random_state=13
        )
        expected[key] = result
    assert CountingKriging.fits == (folds + 1) * (folds + 2)

    CountingKriging.fits = 0
    results = service.evaluate_models(keys, params, X_train, y_train, X_test, y_test)
    assert CountingKriging.fits == (folds + 1) ** 2
    actual = {result["model_key"]: result for result in results}
    for key in keys:
        for field in ("pred_train", "pred_test", "test_rmse", "predicted_r2_train"):
            np.testing.assert_allclose(actual[key][field], expected[key][field])

    standalone = actual["kriging"]["model"]
    ensemble_expert = actual["ensemble"]["model"].experts[2]
    original_theta = ensemble_expert.theta_[0]
    standalone.theta_[0] = 123.0
    assert ensemble_expert.theta_[0] == pytest.approx(original_theta)


def test_backend_training_controls_preserve_standard_defaults():
    standard = service.build_model("ensemble", {})
    fast = service.build_model("ensemble", {"cv_folds": 3, "kriging_n_restarts": 0})
    assert standard.n_folds == 5
    assert standard.experts[2].n_restarts == 5
    assert fast.n_folds == 3
    assert fast.experts[2].n_restarts == 0
    assert service.build_model("kriging", {"kriging_n_restarts": 0}).n_restarts == 0


def test_dashboard_theme_is_persistent_and_independent_of_training():
    pytest.importorskip("dash")
    pytest.importorskip("plotly")
    from ddmo_frontend import app as frontend

    app = frontend.create_app()
    client = app.server.test_client()
    layout = client.get("/_dash-layout").get_json()
    components = [layout]
    while components:
        component = components.pop()
        if isinstance(component, dict):
            props = component.get("props", {})
            if props.get("id") == "theme":
                assert props["value"] == "light"
                assert props["persistence"] is True
                assert props["persistence_type"] == "local"
                assert {option["value"] for option in props["options"]} == {"light", "dark"}
                break
            components.extend(component.values())
        elif isinstance(component, list):
            components.extend(component)
    else:
        pytest.fail("Theme control is missing from the dashboard layout")

    dependencies = client.get("/_dash-dependencies").get_json()
    theme_callback = next(dep for dep in dependencies if dep["output"] == "theme-applied.data")
    assert theme_callback["clientside_function"] is not None
    assert theme_callback["inputs"] == [{"id": "theme", "property": "value"}]
    training = next(dep for dep in dependencies if "model-summary.children" in dep["output"])
    assert all(item["id"] != "theme" for item in training["inputs"] + training["state"])
    for logo in ("logo-light.png", "logo-dark.png"):
        response = client.get(f"/assets/{logo}")
        assert response.status_code == 200
        assert response.mimetype == "image/png"


@pytest.mark.parametrize("mode, folds, restarts", [("fast", 3, 0), ("standard", 5, 5)])
def test_dashboard_training_mode(mode, folds, restarts):
    pytest.importorskip("dash")
    pytest.importorskip("plotly")
    import pandas as pd

    from ddmo_frontend import app as frontend

    app = frontend.create_app()
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    layout = client.get("/_dash-layout").get_json()
    components = [layout]
    while components:
        component = components.pop()
        if isinstance(component, dict):
            props = component.get("props", {})
            if props.get("id") == "training-mode":
                assert props["value"] == "fast"
                break
            components.extend(component.values())
        elif isinstance(component, list):
            components.extend(component)
    else:
        pytest.fail("Training mode control is missing from the dashboard layout")
    callback_key = next(key for key in app.callback_map if "model-summary.children" in key)
    callback = app.callback_map[callback_key]
    frame = pd.DataFrame({"x": np.arange(8.0), "y": np.arange(8.0) ** 2})
    values = {
        "dataset-store": frame.to_json(orient="split"),
        "target-column": "y",
        "feature-columns": ["x"],
        "model-keys": ["ls"],
        "training-mode": mode,
        "ranking-mode": "standard",
        "test-ratio": 0.25,
        "random-state": 0,
        "ls-degree": 2,
        "ls-ridge": 1e-6,
        "ls-lasso": 0,
        "rbf-gamma": 1,
        "rbf-reg": 1e-10,
        "rbf-kernel": "gaussian",
        "kriging-p": 2,
        "kriging-nugget": 1e-10,
        "w-test-rmse": 0.3,
        "w-test-mae": 0.15,
        "w-test-r2": 0.2,
        "w-pred-r2-test": 0.15,
        "w-train-r2": 0.05,
        "w-pred-r2-train": 0.1,
        "w-gap-rmse": 0.05,
    }
    response = client.post(
        "/_dash-update-component",
        json={
            "output": callback_key,
            "outputs": [
                {"id": output.component_id, "property": output.component_property}
                for output in callback["output"]
            ],
            "inputs": [{"id": "train-btn", "property": "n_clicks", "value": 1}],
            "state": [dict(state, value=values[state["id"]]) for state in callback["state"]],
            "changedPropIds": ["train-btn.n_clicks"],
        },
    )
    assert response.status_code == 200
    run_id = response.get_json()["response"]["run-id"]["data"]
    params = frontend._RUNS[run_id]["ls"]["metadata"]["hyperparameters"]
    assert params["cv_folds"] == folds
    assert params["kriging_n_restarts"] == restarts

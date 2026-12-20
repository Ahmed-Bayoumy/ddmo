import numpy as np
import pytest

pytest.importorskip("pandas")

from ddmo import LS, Kriging, RandomForest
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
    assert service.build_model("rf", {}).max_features == 0.8


def test_selected_ensemble_members_share_settings_and_fits(monkeypatch):
    class CountingForest(RandomForest):
        fits = 0

        def fit(self, X, y):
            type(self).fits += 1
            return super().fit(X, y)

    monkeypatch.setattr(service, "RandomForest", CountingForest)
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, (42, 2))
    y = X[:, 0] ** 2 + X[:, 1]
    X_train, X_test, y_train, y_test = service.split_train_test(X, y, 0.25, 4)
    params = {
        "ensemble_members": ["rf", "ls"],
        "rf_n_estimators": 4,
        "rf_max_depth": 3,
        "rf_min_samples_leaf": 2,
        "ls_lasso": 0.2,
        "cv_folds": 3,
        "random_state": 4,
    }
    keys = ["ls", "ensemble", "rf"]
    expected = {}
    for key in keys:
        result = service.evaluate_model(service.build_model(key, params), X_train, y_train, X_test, y_test)
        result["predicted_r2_train"] = service._predicted_r2_train_cv(
            key, params, X_train, y_train, n_folds=3, random_state=4
        )
        expected[key] = result

    CountingForest.fits = 0
    results = service.evaluate_models(keys, params, X_train, y_train, X_test, y_test)
    assert CountingForest.fits == 16
    actual = {result["model_key"]: result for result in results}
    for key in keys:
        for field in ("pred_train", "pred_test", "predicted_r2_train"):
            np.testing.assert_allclose(actual[key][field], expected[key][field])
    forest, ls = actual["ensemble"]["model"].experts
    assert isinstance(forest, RandomForest)
    assert forest.max_depth == 3 and forest.min_samples_leaf == 2
    assert isinstance(ls, LS) and ls.lasso == 0.2
    assert forest is not actual["rf"]["model"]


@pytest.mark.parametrize("members", [[], ["ensemble"], ["rf", "rf"], "rf"])
def test_invalid_ensemble_members_are_rejected(members):
    with pytest.raises(ValueError, match="ensemble|Ensemble"):
        service.build_model("ensemble", {"ensemble_members": members})


def test_dashboard_theme_is_persistent_and_independent_of_training():
    pytest.importorskip("dash")
    pytest.importorskip("dash_ag_grid")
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


def _dashboard_training_values():
    import pandas as pd

    frame = pd.DataFrame({"x": np.arange(8.0), "y": np.arange(8.0) ** 2})
    return {
        "dataset-store": frame.to_json(orient="split"),
        "target-column": "y",
        "feature-columns": ["x"],
        "model-keys": ["ls"],
        "training-mode": "fast",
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
        "rf-n-estimators": 4,
        "rf-max-depth": 3,
        "rf-min-split": 2,
        "rf-min-leaf": 1,
        "rf-max-features": 0.8,
        "rf-bootstrap": ["bootstrap"],
        "ensemble-members": ["ls", "rbf", "kriging"],
        "w-test-rmse": 0.3,
        "w-test-mae": 0.15,
        "w-test-r2": 0.2,
        "w-pred-r2-test": 0.15,
        "w-train-r2": 0.05,
        "w-pred-r2-train": 0.1,
        "w-gap-rmse": 0.05,
    }


def _post_dashboard_training(app, client, values):
    callback_key = next(key for key in app.callback_map if "model-summary.children" in key)
    callback = app.callback_map[callback_key]
    return client.post(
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


@pytest.mark.parametrize("mode, folds, restarts", [("fast", 3, 0), ("standard", 5, 5)])
def test_dashboard_training_mode(mode, folds, restarts):
    pytest.importorskip("dash")
    pytest.importorskip("dash_ag_grid")
    pytest.importorskip("plotly")
    from ddmo_frontend import app as frontend

    app = frontend.create_app()
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    components = [client.get("/_dash-layout").get_json()]
    defaults = {}
    while components:
        component = components.pop()
        if isinstance(component, dict):
            props = component.get("props", {})
            if props.get("id") in ("training-mode", "rf-max-features"):
                defaults[props["id"]] = props["value"]
            components.extend(component.values())
        elif isinstance(component, list):
            components.extend(component)
    assert defaults == {"training-mode": "fast", "rf-max-features": 0.8}
    values = _dashboard_training_values()
    values["training-mode"] = mode
    response = _post_dashboard_training(app, client, values)
    assert response.status_code == 200
    run_id = response.get_json()["response"]["run-id"]["data"]
    params = frontend._RUNS[run_id]["ls"]["metadata"]["hyperparameters"]
    assert params["cv_folds"] == folds
    assert params["kriging_n_restarts"] == restarts


def test_dashboard_trains_selected_ensemble_members_and_reports_invalid_selection():
    pytest.importorskip("dash")
    pytest.importorskip("dash_ag_grid")
    pytest.importorskip("plotly")
    from ddmo_frontend import app as frontend

    app = frontend.create_app()
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    values = _dashboard_training_values()
    values.update({"model-keys": ["ensemble"], "ensemble-members": ["rf", "ls"], "ls-lasso": 0.25})
    response = _post_dashboard_training(app, client, values)
    assert response.status_code == 200
    run_id = response.get_json()["response"]["run-id"]["data"]
    forest, ls = frontend._RUNS[run_id]["ensemble"]["model"].experts
    assert isinstance(forest, RandomForest) and forest.n_estimators == 4 and forest.max_depth == 3
    assert forest.max_features == 0.8
    assert isinstance(ls, LS) and ls.lasso == 0.25

    values["ensemble-members"] = []
    response = _post_dashboard_training(app, client, values)
    assert response.status_code == 200
    assert "Select at least one ensemble member" in str(response.get_json())


def test_dashboard_grids_show_and_clear_training_results():
    pytest.importorskip("dash")
    pytest.importorskip("dash_ag_grid")
    pytest.importorskip("plotly")
    from ddmo_frontend import app as frontend

    app = frontend.create_app()
    client = app.server.test_client()
    components = [client.get("/_dash-layout").get_json()]
    grids = {}
    while components:
        component = components.pop()
        if isinstance(component, dict):
            props = component.get("props", {})
            if props.get("id") in ("ranking-table", "metrics-table"):
                grids[props["id"]] = component
            components.extend(component.values())
        elif isinstance(component, list):
            components.extend(component)
    assert set(grids) == {"ranking-table", "metrics-table"}
    assert all(grid["type"] == "AgGrid" for grid in grids.values())
    assert grids["ranking-table"]["props"]["defaultColDef"]["sortable"] is True
    assert grids["metrics-table"]["props"]["defaultColDef"]["sortable"] is False

    values = _dashboard_training_values()
    response = _post_dashboard_training(app, client, values)
    assert response.status_code == 200
    result = response.get_json()["response"]
    ranking = result["ranking-table"]
    assert ranking["rowData"][0]["Rank"] == 1
    assert isinstance(ranking["rowData"][0]["Test RMSE"], float)
    assert {col["field"] for col in ranking["columnDefs"]} == set(ranking["rowData"][0])
    assert [row["Metric"] for row in result["metrics-table"]["rowData"]][:2] == ["R2", "Predicted R2"]

    values["model-keys"] = []
    response = _post_dashboard_training(app, client, values)
    result = response.get_json()["response"]
    assert result["ranking-table"] == {"rowData": [], "columnDefs": []}
    assert result["metrics-table"] == {"rowData": [], "columnDefs": []}

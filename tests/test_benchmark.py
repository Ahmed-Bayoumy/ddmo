from pathlib import Path

import pytest

pytest.importorskip("pandas")

from BM import benchmark


def test_fast_kriging_restarts_reach_standalone_and_ensemble_workers(monkeypatch):
    class CheckedKriging(benchmark.Kriging):
        def __init__(self, **kwargs):
            assert kwargs["n_restarts"] == 0
            super().__init__(**kwargs)

    monkeypatch.setattr(benchmark, "Kriging", CheckedKriging)
    monkeypatch.setattr(benchmark, "_WORKER_DATA", {})
    monkeypatch.setattr(benchmark, "_WORKER_OPTIONS", {"score_space": "model"})
    monkeypatch.setattr(benchmark, "_WORKER_KRIGING_RESTARTS", 2)
    data_dir = Path(__file__).resolve().parents[1] / "BM" / "datasets"
    benchmark._init_worker(str(data_dir), ["heat_pin_fin"], "model", 0)

    for model in ("Kriging", "RandomForest", "Ensemble", "Ensemble+RF"):
        result = benchmark.run_task(("heat_pin_fin", model, 0, 50, 0))
        assert result["error"] == ""


def test_benchmark_restart_argument():
    assert benchmark.parse_args([]).kriging_restarts == 2
    assert benchmark.parse_args(["--kriging-restarts", "0"]).kriging_restarts == 0
    with pytest.raises(SystemExit):
        benchmark.parse_args(["--kriging-restarts", "-1"])


def test_random_forest_and_configurable_ensemble_benchmark():
    forest = benchmark.build_model("RandomForest", seed=7, kriging_restarts=0)
    extended = benchmark.build_model("Ensemble+RF", seed=7, kriging_restarts=0)
    assert forest.n_estimators == 50 and forest.random_state == 7
    assert [type(expert) for expert in extended.experts] == [
        benchmark.LS, benchmark.RBF, benchmark.Kriging, benchmark.RandomForest
    ]
    assert extended.experts[-1].random_state == forest.random_state
    assert extended.experts[2].n_restarts == 0
    assert len(benchmark.build_model("Ensemble", seed=7).experts) == 3

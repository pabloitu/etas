"""Tests for the floatCSEP entry point (etas.cmd.run)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from etas.cmd.run import parse_args, read_args, read_catalog, run, to_csep
from tests.conftest import INPUT

THETA_0 = {"log10_mu": -5.8, "log10_k0": -2.6, "a": 1.8, "log10_c": -2.5,
           "omega": -0.02, "log10_tau": 3.5, "log10_d": -0.85,
           "gamma": 1.3, "rho": 0.66}


def csep_catalog(path):
    cat = pd.read_csv(INPUT / "example_catalog.csv")
    cat = cat[cat.time < "1986-01-01"]
    pd.DataFrame({
        "lon": cat.longitude, "lat": cat.latitude, "mag": cat.magnitude,
        "time_string": pd.to_datetime(cat.time).dt.strftime(
            "%Y-%m-%dT%H:%M:%S.%f"),
        "depth": 5.0, "catalog_id": 0, "event_id": cat.id,
    }).to_csv(path, index=False)


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input").mkdir()
    shutil.copy(INPUT / "california_shape.npy", tmp_path / "region.npy")
    csep_catalog(tmp_path / "input" / "catalog.csv")
    args = {
        "start_date": "1986-01-01T00:00:00",
        "end_date": "1986-01-08T00:00:00",
        "fn_catalog": "catalog.csv",
        "shape_coords": "region.npy",
        "auxiliary_start": "1971-01-01 00:00:00",
        "timewindow_start": "1981-01-01 00:00:00",
        "theta_0": THETA_0,
        "mc": 3.6,
        "delta_m": 0.1,
        "coppersmith_multiplier": 100,
        "n_sims": 20,
        "seed": 3,
    }
    with open(tmp_path / "input" / "args.json", "w") as f:
        json.dump(args, f)
    return tmp_path


def test_read_catalog_both_formats(tmp_path):
    csep_catalog(tmp_path / "csep.csv")
    a = read_catalog(tmp_path / "csep.csv")
    b = read_catalog(INPUT / "example_catalog.csv")
    for c in ("latitude", "longitude", "time", "magnitude"):
        assert c in a.columns and c in b.columns
    assert a["time"].dtype.kind == "M" and b["time"].dtype.kind == "M"
    assert np.allclose(a.magnitude, b.loc[a.index].magnitude)
    assert ((a.time - b.loc[a.index].time).abs() < pd.Timedelta("1ms")).all()


def test_read_args_formats(tmp_path):
    (tmp_path / "a.txt").write_text(
        "start_date = 2020-01-01T00:00:00\nn_sims = 10\nmc = 3.5\n")
    (tmp_path / "a.yml").write_text("start_date: 2020-01-01\nn_sims: 10\n")
    txt = read_args(tmp_path / "a.txt")
    assert txt["n_sims"] == 10 and txt["mc"] == 3.5
    assert txt["start_date"] == "2020-01-01T00:00:00"
    pytest.importorskip("yaml")
    assert read_args(tmp_path / "a.yml")["n_sims"] == 10


def test_parse_args_paths(model):
    cfg = parse_args(model / "input" / "args.json")
    assert cfg["fn_catalog"] == (model / "input" / "catalog.csv").as_posix()
    assert cfg["shape_coords"] == (model / "region.npy").as_posix()
    assert cfg["forecast_path"] == (
        model / "forecasts" / "etas_1986-01-01_1986-01-08.csv").as_posix()
    assert cfg["forecast_duration"] == 7
    assert cfg["n_simulations"] == 20


def test_to_csep_columns():
    df = pd.DataFrame({"latitude": [1.0], "longitude": [2.0],
                       "magnitude": [3.6], "catalog_id": [4],
                       "time": [pd.Timestamp("2020-01-01 10:00:00.5")]})
    out = to_csep(df, offset=7)
    assert list(out.columns) == ["lon", "lat", "mag", "time_string", "depth",
                                 "catalog_id", "event_id"]
    assert out.time_string[0] == "2020-01-01T10:00:00"
    assert out.event_id[0] == 7


@pytest.mark.slow
def test_run_writes_reproducible_forecast(model):
    fn = run(model / "input" / "args.json")
    first = pd.read_csv(fn)
    assert fn.name == "etas_1986-01-01_1986-01-08.csv"
    assert first.catalog_id.between(0, 19).all()
    assert (first.mag >= 3.6 - 0.05).all()
    assert pd.to_datetime(first.time_string).between(
        "1986-01-01", "1986-01-08").all()
    assert first.event_id.is_unique
    run(model / "input" / "args.json")
    pd.testing.assert_frame_equal(first, pd.read_csv(fn))


@pytest.mark.slow
def test_run_same_forecast_for_any_n_jobs(model):
    a = pd.read_csv(run(model / "input" / "args.json", n_jobs=2))
    b = pd.read_csv(run(model / "input" / "args.json", n_jobs=1))
    pd.testing.assert_frame_equal(a, b)


def test_parse_args_kwargs_before_derived_keys(model):
    cfg = parse_args(model / "input" / "args.json", prefix="x",
                     end_date="1986-01-03T00:00:00", n_sims=5)
    assert cfg["forecast_path"] == (
        model / "forecasts" / "x_1986-01-01_1986-01-03.csv").as_posix()
    assert cfg["forecast_duration"] == 2
    assert cfg["n_simulations"] == 5


def test_parse_args_staged(model, tmp_path_factory):
    staged = tmp_path_factory.mktemp("run") / "2020-01-01_2020-01-02" / "input" / "etas"
    staged.mkdir(parents=True)
    shutil.copy(model / "input" / "args.json", staged / "args.json")
    cfg = parse_args(staged / "args.json")
    assert cfg["fn_catalog"] == (staged / "catalog.csv").as_posix()
    assert cfg["shape_coords"] == (model / "region.npy").as_posix()
    assert cfg["forecast_path"] == (
        model / "forecasts" / "etas_1986-01-01_1986-01-08.csv").as_posix()

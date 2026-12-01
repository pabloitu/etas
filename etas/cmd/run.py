"""Command line entry point for floatCSEP and other CSEP experiments.

Reads the arguments file written by floatCSEP (``input/args.json`` by
default), inverts the ETAS parameters on ``input/catalog.csv`` up to
``start_date`` (or reuses stored parameters), and writes the simulated
catalogs as a CSEP catalog forecast to
``forecasts/<prefix>_<start>_<end>.csv``.
"""
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from etas import set_up_logger
from etas.inversion import ETASParameterCalculation
from etas.simulation import ETASSimulation

CSEP_COLS = ["lon", "lat", "mag", "time_string", "depth", "catalog_id",
             "event_id"]
CSEP_NAMES = {"lon": "longitude", "lat": "latitude", "mag": "magnitude",
              "time_string": "time"}


def read_catalog(fn):
    """Read a catalog in CSEP format (lon, lat, mag, time_string, ...) or
    in the format of this package (index, latitude, longitude, time,
    magnitude)."""
    cat = pd.read_csv(fn)
    if "time_string" in cat.columns:
        cat = cat.rename(columns=CSEP_NAMES)
        if "event_id" in cat.columns:
            cat = cat.set_index("event_id")
    else:
        cat = cat.set_index(cat.columns[0])
    cat["time"] = pd.to_datetime(cat["time"], format="ISO8601")
    return cat


def read_args(path):
    """Read a json, yaml or ``key = value`` arguments file."""
    path = Path(path)
    if path.suffix in (".yml", ".yaml"):
        import yaml
        with open(path) as f:
            return yaml.safe_load(f) or {}
    if path.suffix == ".json":
        with open(path) as f:
            return json.load(f)
    cfg = {}
    for line in path.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            try:
                cfg[k.strip()] = json.loads(v.strip())
            except json.JSONDecodeError:
                cfg[k.strip()] = v.strip()
    return cfg


def parse_args(path):
    """Arguments file to the configuration of the inversion and forecast.

    Relative paths are taken from the folder of the arguments file. The
    forecast goes to ``../forecasts`` from there, as floatCSEP expects.
    """
    path = Path(path).resolve()
    cfg = read_args(path)
    root = path.parent
    start = datetime.fromisoformat(str(cfg["start_date"]))
    end = datetime.fromisoformat(str(cfg["end_date"]))

    cfg["timewindow_end"] = start
    cfg["forecast_duration"] = (end - start).total_seconds() / 86400
    n = cfg.get("n_sims", cfg.get("n_simulations", 100))
    cfg["n_simulations"] = int(n)
    for key in ("shape_coords", "fn_catalog", "data_path"):
        if isinstance(cfg.get(key), str):
            cfg[key] = (root / cfg[key]).resolve().as_posix()

    prefix = cfg.get("prefix", "etas")
    fn = f"{prefix}_{start.date().isoformat()}_{end.date().isoformat()}.csv"
    cfg["forecast_path"] = (root.parent / "forecasts" / fn).as_posix()
    return cfg


def to_csep(df, offset=0):
    """Simulated events to the CSEP catalog format."""
    return pd.DataFrame({
        "lon": df["longitude"].to_numpy(),
        "lat": df["latitude"].to_numpy(),
        "mag": df["magnitude"].to_numpy(),
        "time_string": pd.to_datetime(df["time"]).dt.strftime(
            "%Y-%m-%dT%H:%M:%S"),
        "depth": df["depth"].to_numpy() if "depth" in df else 0.0,
        "catalog_id": df["catalog_id"].to_numpy() if "catalog_id" in df else 0,
        "event_id": np.arange(offset, offset + len(df)),
    })


def run(config_path="input/args.json", **kwargs):
    cfg = parse_args(config_path)
    cfg.update(kwargs)
    log = logging.getLogger("etas")

    if cfg.keys() & {"theta", "final_parameters"}:
        calc = ETASParameterCalculation.load_calculation(cfg)
    else:
        if "catalog" not in cfg:
            cfg["catalog"] = read_catalog(cfg.pop("fn_catalog"))
        calc = ETASParameterCalculation(cfg)
        calc.prepare()
        calc.invert()
        if cfg.get("data_path"):
            calc.store_results(cfg["data_path"] + "/")

    if cfg.get("seed") is not None:
        np.random.seed(int(cfg["seed"]))
    sim = ETASSimulation(calc, m_max=cfg.get("m_max"))
    sim.prepare()

    out = Path(cfg["forecast_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    with open(out, "w") as f:
        f.write(",".join(CSEP_COLS) + "\n")
        for chunk in sim.simulate(
                forecast_n_days=cfg["forecast_duration"],
                n_simulations=cfg["n_simulations"],
                m_threshold=cfg.get("m_threshold"),
                n_jobs=int(cfg.get("n_jobs", 1))):
            chunk = to_csep(chunk, offset)
            offset += len(chunk)
            chunk.to_csv(f, header=False, index=False)
    log.info("forecast with {} events written to {}".format(offset, out))
    return out


def default_args():
    """``input/args.json`` in the working folder, or else next to the
    package, where floatCSEP writes it when running from a conda or venv
    environment."""
    local = Path("input/args.json")
    if local.exists():
        return local
    return Path(__file__).resolve().parents[2] / "input" / "args.json"


def main():
    p = argparse.ArgumentParser(description="ETAS forecast for floatCSEP")
    p.add_argument("config", nargs="?", default=None,
                   help="arguments file (default input/args.json)")
    p.add_argument("-c", "--config_path", default=None)
    p.add_argument("-l", "--log_level", default="INFO")
    a = p.parse_args()
    level = getattr(logging, a.log_level.upper(), logging.INFO)
    set_up_logger(level=level)
    logging.getLogger("etas.simulation").setLevel(max(level, logging.WARNING))
    run(a.config or a.config_path or default_args())


if __name__ == "__main__":
    main()

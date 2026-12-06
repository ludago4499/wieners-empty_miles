'''
Collect the metrics of every run from one or more result folders and rank configurations.

Usage:
    python recolectar.py CARPETA1 [CARPETA2 ...]

Each folder is a copy of a machine's resultados folder. Writes
resumen_runs.csv (every metric row) and ranking.csv (one row per configuration,
averaged over seeds) next to this script.
'''

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def collect(*, folders: list[Path]) -> pd.DataFrame:
    '''
    Read every metricas.csv under the given folders.

    Args:
        folders: result folders copied from each machine

    Returns:
        Concatenated metrics, one row per run, split, population, target and variant.

    Raises:
        FileNotFoundError if no metricas.csv is found.
    '''
    files = [f for d in folders for f in d.rglob("metricas.csv")]
    if not files:
        raise FileNotFoundError("no metricas.csv found")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(
        ["run", "split", "poblacion", "target", "variant"])


def rank(*, runs: pd.DataFrame) -> pd.DataFrame:
    '''
    Rank configurations by calibrated validation error on commercial dispatches.

    All configurations are compared on the same population (commercial dispatches of
    the validation split), so models trained with and without DH rows are comparable.

    Args:
        runs: output of collect

    Returns:
        One row per configuration with mean and spread over seeds, best first.

    Raises:
        None.
    '''
    sel = runs[(runs["split"] == "validation") & (runs["poblacion"] == "comercial") & (runs["variant"] == "calibrada")]
    wide = sel.pivot_table(index=["config", "seed"], columns="target", values=["MAE", "RMSE", "R2"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    g = wide.groupby("config")
    out = g.agg(
        semillas=("seed", "nunique"),
        MAE_vacias=("MAE_EMPTY_MILES", "mean"), MAE_vacias_sd=("MAE_EMPTY_MILES", "std"),
        R2_vacias=("R2_EMPTY_MILES", "mean"), RMSE_vacias=("RMSE_EMPTY_MILES", "mean"),
        MAE_cargadas=("MAE_LOADED_MILES", "mean"), R2_cargadas=("R2_LOADED_MILES", "mean"),
    ).reset_index()
    test = runs[(runs["split"] == "test") & (runs["poblacion"] == "comercial") & (runs["variant"] == "calibrada") & (runs["target"] == "EMPTY_MILES")]
    out = out.merge(test.groupby("config").agg(MAE_vacias_test=("MAE", "mean"), R2_vacias_test=("R2", "mean"),
                                                sesgo_test_pct=("sesgo_pct", "mean")).reset_index(), on="config", how="left")
    return out.sort_values("MAE_vacias").round(4)


def main() -> None:
    '''
    Collect, rank and save.

    Args:
        none

    Returns:
        None.

    Raises:
        SystemExit if no folder is given.
    '''
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    runs = collect(folders=[Path(p) for p in sys.argv[1:]])
    ranking = rank(runs=runs)
    runs.to_csv(HERE / "resumen_runs.csv", index=False)
    ranking.to_csv(HERE / "ranking.csv", index=False)
    print(ranking.to_string(index=False))


if __name__ == "__main__":
    main()

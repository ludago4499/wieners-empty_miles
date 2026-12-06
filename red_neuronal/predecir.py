'''
Load a trained run and predict calibrated empty and loaded miles.

Usage from Python:
    from predecir import cargar_modelo, predecir
    modelo = cargar_modelo(carpeta="resultados/G_COM_LOG_W_s42")
    pred = predecir(modelo=modelo, df=tabla)   # columns PRED_EMPTY_MILES, PRED_LOADED_MILES

The table must have the feature columns of dataset_nn.parquet used by that
configuration (see config.json -> config -> cat and num).
'''

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def cargar_modelo(*, carpeta: str | Path) -> dict:
    '''
    Load the Keras model and its settings from a run folder.

    Args:
        carpeta: run folder with modelo.keras and config.json

    Returns:
        Dictionary with the model, configuration, vocabulary, scale and calibration factor.

    Raises:
        FileNotFoundError if the folder lacks modelo.keras or config.json.
    '''
    import keras

    carpeta = Path(carpeta)
    for f in ["modelo.keras", "config.json"]:
        if not (carpeta / f).exists():
            raise FileNotFoundError(carpeta / f)
    info = json.load(open(carpeta / "config.json", encoding="utf-8"))
    info["model"] = keras.models.load_model(carpeta / "modelo.keras", compile=False)
    return info


def predecir(*, modelo: dict, df: pd.DataFrame, calibrada: bool = True) -> pd.DataFrame:
    '''
    Predict empty and loaded miles for every row of a feature table.

    Args:
        modelo:    output of cargar_modelo
        df:        rows with the categorical and numeric columns of the configuration
        calibrada: whether to apply the calibration factor fitted on validation

    Returns:
        Dataframe with PRED_EMPTY_MILES and PRED_LOADED_MILES, same index as df.

    Raises:
        KeyError if a required feature column is missing.
    '''
    cfg = modelo["config"]
    missing = [c for c in cfg["cat"] + cfg["num"] if c not in df.columns]
    if missing:
        raise KeyError(f"missing feature columns: {missing}")
    x = {c: df[c].astype("string").map(modelo["vocab"][c]).fillna(0).astype("int32").to_numpy().reshape(-1, 1)
         for c in cfg["cat"]}
    x["variables_numericas"] = df[cfg["num"]].astype("float32").fillna(0).to_numpy()
    z = modelo["model"].predict(x, batch_size=8192, verbose=0)
    scale = np.asarray(modelo["scale"])
    y = np.expm1(np.clip(z * scale, 0, 12)) if cfg["mode"] == "log" else z * scale
    if calibrada:
        y = y * np.asarray(modelo["factor"])
    return pd.DataFrame(y, index=df.index, columns=["PRED_EMPTY_MILES", "PRED_LOADED_MILES"])


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("usage: python predecir.py RUN_FOLDER")
    here = Path(__file__).resolve().parent
    data = pd.read_parquet(here / "dataset_nn.parquet")
    test = data[(data["SPLIT"] == "test") & ~data["IS_DH"]]
    m = cargar_modelo(carpeta=sys.argv[1])
    p = predecir(modelo=m, df=test)
    print("test comercial MAE vacias:", round(float((p["PRED_EMPTY_MILES"] - test["EMPTY_MILES"]).abs().mean()), 2))

'''
Train one configuration of the empty-miles MLP (same design as modelo_red_v2).

Design kept from the team's saved models: one embedding per categorical input
with size min(24, max(6, round(2 * sqrt(n)))), normalized numeric inputs, dense
blocks with BatchNormalization and Dropout, two softplus outputs
(EMPTY_MILES, LOADED_MILES), Adam, ReduceLROnPlateau, early stopping and a
calibration factor per target fitted on validation.

Usage:
    python train_nn.py --config G_COM_LOG_W --seed 42 --threads 4
    python train_nn.py --list
'''

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset_nn.parquet"
RESULTS = HERE / "resultados"
TARGETS = ["EMPTY_MILES", "LOADED_MILES"]

FEATURES: dict[str, dict[str, list[str]]] = {
    "B": {  # same inputs as modelo_red_v2 A to D, cities without state
        "cat": ["NORTHBOUND_SOUTHBOUND_TYPE", "LINE_OF_BUSINESS", "C_O", "C_D", "SHIPPER_CODE"],
        "num": ["DISPATCH_SEQUENCE", "START_MONTH", "START_DOW"],
    },
}
FEATURES["X"] = {  # B plus previous dispatch context (modelo_red v1 / E_contexto)
    "cat": FEATURES["B"]["cat"] + ["TRUCK_TERMINAL", "TRUCK_DIVISION", "DISPATCH_TERMINAL_LINE_OF_BUSINESS", "PREV_DEST", "PREV_TIPO"],
    "num": FEATURES["B"]["num"] + ["DIAS_LIBRE", "MISMA_CIUDAD_PREV", "ES_PRIMERO", "CONTEXTO_VALIDO"],
}
FEATURES["G"] = {  # X plus distances from Location_Keys coordinates
    "cat": FEATURES["X"]["cat"],
    "num": FEATURES["X"]["num"] + ["DIST_OD_KM", "DIST_PREV_KM", "GEO_OD_OK", "GEO_PREV_OK"],
}
FEATURES["F"] = {  # G plus time windows of the November 17 extract
    "cat": FEATURES["G"]["cat"] + ["REQUIRED_DELIVERY_FLAG"],
    "num": FEATURES["G"]["num"] + ["PICKUP_WIN_H", "DELIV_WIN_H", "PICKUP_TO_DELIV_H", "PICKUP_VS_START_D", "WIN_OK"],
}
HEADS = {"LOG": ("log", "huber"), "MSE": ("linear", "mse")}
WIDTHS = {
    "W": ([256, 128, 64], [0.25, 0.2, 0.1]),  # modelo_red_v2 A and B
    "C": ([64, 32], [0.25, 0.2]),  # modelo_red_v2 C, D and E
    "L": ([512, 256, 128], [0.3, 0.2, 0.1]),  # wider, new
}
SCOPES = ["COM", "ALL"]  # commercial dispatches only, or all with the DH flag as input


def all_configs() -> list[str]:
    '''
    List every configuration name as FEATURES_SCOPE_HEAD_WIDTH.

    Args:
        none

    Returns:
        Configuration names, e.g. G_COM_LOG_W.

    Raises:
        None.
    '''
    return [f"{f}_{s}_{h}_{w}" for f in FEATURES for s in SCOPES for h in HEADS for w in WIDTHS]


def parse_config(*, name: str) -> dict:
    '''
    Turn a configuration name into its settings.

    Args:
        name: configuration name, e.g. G_COM_LOG_W

    Returns:
        Dictionary with features, scope, mode, loss, widths and dropout.

    Raises:
        ValueError if the name is not a valid configuration.
    '''
    try:
        f, s, h, w = name.split("_")
        feats = FEATURES[f]
        mode, loss = HEADS[h]
        widths, dropout = WIDTHS[w]
    except (ValueError, KeyError) as exc:
        raise ValueError(f"unknown config {name}; use --list") from exc
    if s not in SCOPES:
        raise ValueError(f"unknown scope {s}")
    num = feats["num"] + (["IS_DH_NUM"] if s == "ALL" else [])
    return {"name": name, "cat": feats["cat"], "num": num, "scope": s, "mode": mode,
            "loss": loss, "widths": widths, "dropout": dropout}


def emb_dim(*, n: int) -> int:
    '''
    Embedding size rule recovered from the team's saved models.

    Args:
        n: number of categories including the unknown index

    Returns:
        Embedding dimension.

    Raises:
        None.
    '''
    return int(min(24, max(6, round(2 * np.sqrt(n)))))


def encode(
    *,
    df: pd.DataFrame,
    cat: list[str],
    vocab: dict[str, dict[str, int]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]]]:
    '''
    Map categorical columns to integer indices, 0 for unknown or missing.

    Args:
        df:    rows to encode
        cat:   categorical columns
        vocab: existing vocabulary; built from df when None

    Returns:
        A tuple with one int32 array per column and the vocabulary used.

    Raises:
        KeyError if a column is missing.
    '''
    if vocab is None:
        vocab = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].dropna().astype(str).unique()))} for c in cat}
    arrays = {c: df[c].astype("string").map(vocab[c]).fillna(0).astype("int32").to_numpy().reshape(-1, 1) for c in cat}
    return arrays, vocab


def build_model(*, cfg: dict, vocab: dict[str, dict[str, int]], num_train: np.ndarray, seed: int):
    '''
    Build and compile the Keras model for one configuration.

    Args:
        cfg:       settings from parse_config
        vocab:     categorical vocabulary
        num_train: numeric training matrix used to adapt the normalization layer
        seed:      random seed

    Returns:
        Compiled keras.Model.

    Raises:
        ValueError if the loss is unknown.
    '''
    import keras
    from keras import layers

    keras.utils.set_random_seed(seed)
    inputs, parts = [], []
    for c in cfg["cat"]:
        n = len(vocab[c]) + 1
        x_in = keras.Input(shape=(1,), dtype="int32", name=c)
        inputs.append(x_in)
        parts.append(layers.Flatten()(layers.Embedding(n, emb_dim(n=n))(x_in)))
    num_in = keras.Input(shape=(num_train.shape[1],), dtype="float32", name="variables_numericas")
    norm = layers.Normalization()
    norm.adapt(num_train)
    inputs.append(num_in)
    parts.append(norm(num_in))
    x = layers.Concatenate()(parts)
    for units, rate in zip(cfg["widths"], cfg["dropout"]):
        x = layers.Dense(units, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(rate)(x)
    out = layers.Dense(len(TARGETS), activation="softplus", name="millas_transformadas")(x)
    model = keras.Model(inputs, out)
    losses = {"huber": keras.losses.Huber(), "mse": keras.losses.MeanSquaredError()}
    if cfg["loss"] not in losses:
        raise ValueError(cfg["loss"])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=losses[cfg["loss"]])
    return model


def metrics(*, y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    '''
    MAE, RMSE, R2 and aggregate bias for one target.

    Args:
        y: true values
        p: predictions

    Returns:
        Dictionary of metrics.

    Raises:
        None.
    '''
    err = p - y
    ss = float(((y - y.mean()) ** 2).sum())
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "R2": float(1 - (err ** 2).sum() / ss) if ss > 0 else float("nan"),
            "sesgo_pct": float(100 * err.sum() / y.sum()) if y.sum() else float("nan")}


def main() -> None:
    '''
    Parse arguments, train one configuration and save model, history and metrics.

    Args:
        none

    Returns:
        None.

    Raises:
        FileNotFoundError if dataset_nn.parquet is not next to the script.
    '''
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for TensorFlow, 0 = all")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--max-min", type=float, default=25.0, help="time budget per run in minutes")
    ap.add_argument("--sample", type=float, default=1.0, help="fraction of train rows, for quick tests")
    ap.add_argument("--patience", type=int, default=3, help="early stopping patience in epochs")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(all_configs()))
        return
    cfg = parse_config(name=a.config)
    if a.threads:
        os.environ["TF_NUM_INTRAOP_THREADS"] = str(a.threads)
        os.environ["TF_NUM_INTEROP_THREADS"] = "2"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    import tensorflow as tf
    if a.threads:
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)

    if not DATA.exists():
        raise FileNotFoundError(DATA)
    run_id = f"{cfg['name']}_s{a.seed}"
    out_dir = RESULTS / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = pd.read_parquet(DATA)
    for c in cfg["num"]:
        df[c] = df[c].astype("float32").fillna(0)
    scope_mask = ~df["IS_DH"] if cfg["scope"] == "COM" else pd.Series(True, index=df.index)
    tr = df[(df["SPLIT"] == "train") & scope_mask]
    if a.sample < 1:
        tr = tr.sample(frac=a.sample, random_state=a.seed)
    va_all, te_all = df[df["SPLIT"] == "validation"], df[df["SPLIT"] == "test"]
    va = va_all[scope_mask.loc[va_all.index]]

    y_tr = tr[TARGETS].to_numpy("float32")
    if cfg["mode"] == "log":
        scale = np.log1p(y_tr).mean(axis=0)
        fwd = lambda y: np.log1p(y) / scale
        inv = lambda z: np.expm1(np.clip(z * scale, 0, 12))
    else:
        scale = y_tr.mean(axis=0)
        fwd = lambda y: y / scale
        inv = lambda z: z * scale

    x_tr, vocab = encode(df=tr, cat=cfg["cat"])
    x_tr["variables_numericas"] = tr[cfg["num"]].to_numpy("float32")

    def inputs_of(d: pd.DataFrame) -> dict[str, np.ndarray]:
        x, _ = encode(df=d, cat=cfg["cat"], vocab=vocab)
        x["variables_numericas"] = d[cfg["num"]].to_numpy("float32")
        return x

    x_va = inputs_of(va)
    model = build_model(cfg=cfg, vocab=vocab, num_train=x_tr["variables_numericas"], seed=a.seed)

    deadline = t0 + a.max_min * 60

    class TimeBudget(keras.callbacks.Callback):
        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            if time.time() > deadline:
                self.model.stop_training = True

    hist = model.fit(
        x_tr, fwd(y_tr),
        validation_data=(x_va, fwd(va[TARGETS].to_numpy("float32"))),
        epochs=a.epochs, batch_size=a.batch, verbose=2,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=a.patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=max(1, a.patience // 3), min_lr=1e-5),
            TimeBudget(),
        ],
    )

    def predict(d: pd.DataFrame) -> np.ndarray:
        return inv(model.predict(inputs_of(d), batch_size=8192, verbose=0))

    # calibrate on commercial validation dispatches, the population used to rank configurations
    va_com = va_all[~va_all["IS_DH"]]
    p_va = predict(va_com)
    factor = va_com[TARGETS].to_numpy().sum(axis=0) / np.maximum(p_va.sum(axis=0), 1e-9)

    rows = []
    for split_name, d in [("validation", va_all), ("test", te_all)]:
        p = predict(d)
        for pop_name, mask in [("comercial", ~d["IS_DH"].to_numpy()), ("todos", np.ones(len(d), bool))]:
            if cfg["scope"] == "COM" and pop_name == "todos":
                continue
            for j, tgt in enumerate(TARGETS):
                y = d[tgt].to_numpy()[mask]
                for variant, pj in [("raw", p[mask, j]), ("calibrada", p[mask, j] * factor[j])]:
                    rows.append({"run": run_id, "config": cfg["name"], "seed": a.seed, "split": split_name,
                                 "poblacion": pop_name, "target": tgt, "variant": variant, "n": int(mask.sum()),
                                 **metrics(y=y, p=pj)})
    res = pd.DataFrame(rows)
    minutes = (time.time() - t0) / 60
    res["epochs"] = len(hist.history["loss"])
    res["minutos"] = round(minutes, 1)
    res["host"] = socket.gethostname()

    model.save(out_dir / "modelo.keras")
    pd.DataFrame(hist.history).to_csv(out_dir / "historia.csv", index=False)
    res.to_csv(out_dir / "metricas.csv", index=False)
    json.dump({"config": cfg, "seed": a.seed, "scale": scale.tolist(), "factor": factor.tolist(),
               "vocab": vocab, "n_train": len(tr), "epochs": len(hist.history["loss"]),
               "minutos": round(minutes, 1), "host": socket.gethostname()},
              open(out_dir / "config.json", "w"), ensure_ascii=False)
    key = res[(res["split"] == "validation") & (res["poblacion"] == "comercial") & (res["target"] == "EMPTY_MILES") & (res["variant"] == "calibrada")]
    print(f"DONE {run_id}: {minutes:.1f} min, {len(hist.history['loss'])} epochs, "
          f"val comercial EMPTY calibrada MAE={key['MAE'].iloc[0]:.2f} R2={key['R2'].iloc[0]:.3f}")


if __name__ == "__main__":
    main()

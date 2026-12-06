'''
Cleaning, temporal 80/10/10 split by order, and deadhead (DH) count for the
Transmex masked extract (2026-11-17).

Run from the folder that contains the CSV:
    python split_y_dh.py

Outputs (same folder):
    split_ordenes.csv     one row per kept order: ORDER_NUMBER, FIRST_START, SPLIT
    exclusiones_v2.csv    rows and orders removed by each cleaning rule
    dh_resumen.csv        DH counts (LOADED_MILES == 0) overall and by split
    dh_por_anio.csv       DH counts by year of dispatch start
'''

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_FILE = "Transmex_student_extract_masked_2026-11-17.csv"
TRAIN_FRAC = 0.80
VAL_FRAC = 0.10  # the remaining 10% goes to test


def load_raw(*, path: Path) -> pd.DataFrame:
    '''
    Load the raw extract and parse dispatch dates.

    Args:
        path: path to the raw CSV

    Returns:
        Dataframe with DISPATCH_START_DATE and DISPATCH_END_DATE as datetimes.

    Raises:
        FileNotFoundError if the CSV does not exist.
    '''
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, low_memory=False)
    for col in ["DISPATCH_START_DATE", "DISPATCH_END_DATE"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def clean_orders(
    *,
    df: pd.DataFrame,
    drop_zero_total: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Keep only valid orders with status E.

    Dispatches with TOTAL_MILES == 0 are dropped first as single rows, so an
    order made only of them disappears and an order that also moved keeps its
    moving dispatches. After that, an order is removed whole if any of its
    dispatches breaks a rule, so every surviving order can go to one split.

    Args:
        df:              raw dispatch-level dataframe
        drop_zero_total: whether to drop dispatches with zero total miles

    Returns:
        A tuple with the clean dataframe and a log dataframe with the rows and
        orders removed by each rule.

    Raises:
        ValueError if a required column is missing.
    '''
    required = {
        "ORDER_NUMBER", "DISPATCH_NUMBER", "ORDER_STATUS", "EMPTY_MILES",
        "LOADED_MILES", "TOTAL_MILES", "DISPATCH_START_DATE", "DISPATCH_END_DATE",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    log_rows = [{"regla": "base cruda", "despachos": len(df), "ordenes": df["ORDER_NUMBER"].nunique()}]
    if drop_zero_total:
        zero = df["TOTAL_MILES"].eq(0)
        n_orders_before = df["ORDER_NUMBER"].nunique()
        df = df[~zero].copy()
        log_rows.append({
            "regla": "fuera: despachos con 0 millas totales",
            "despachos": int(zero.sum()),
            "ordenes": n_orders_before - df["ORDER_NUMBER"].nunique(),  # orders left with no dispatch
        })

    order = df["ORDER_NUMBER"]
    n_status = df.groupby("ORDER_NUMBER")["ORDER_STATUS"].transform("nunique")

    # Dispatch-level flags; any flag removes the whole order.
    rules: dict[str, pd.Series] = {
        "estatus distinto de E": df["ORDER_STATUS"].ne("E"),
        "orden con estatus mezclados": n_status.gt(1),
        "duplicado orden+despacho": df.duplicated(["ORDER_NUMBER", "DISPATCH_NUMBER"], keep=False),
        "sin orden": order.isna(),
        "fecha inicio faltante": df["DISPATCH_START_DATE"].isna(),
        "fecha fin faltante": df["DISPATCH_END_DATE"].isna(),
        "fin antes de inicio": df["DISPATCH_END_DATE"] < df["DISPATCH_START_DATE"],
        "millas negativas": df[["EMPTY_MILES", "LOADED_MILES", "TOTAL_MILES"]].lt(0).any(axis=1),
        "millas no suman": (df["EMPTY_MILES"] + df["LOADED_MILES"]).ne(df["TOTAL_MILES"]),
    }

    bad_orders: set[str] = set()
    for name, flag in rules.items():
        hit = set(order[flag].dropna())
        new = hit - bad_orders  # orders removed for the first time by this rule
        bad_orders |= hit
        log_rows.append({
            "regla": f"fuera: {name}",
            "despachos": int(order.isin(new).sum()),
            "ordenes": len(new),
        })

    clean = df[~order.isin(bad_orders) & order.notna()].copy()
    log_rows.append({"regla": "quedan", "despachos": len(clean), "ordenes": clean["ORDER_NUMBER"].nunique()})
    return clean, pd.DataFrame(log_rows)


def temporal_split(
    *,
    df: pd.DataFrame,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> pd.DataFrame:
    '''
    Assign each order to train, validation or test by the date of its first dispatch.

    Cuts are placed on day boundaries, so all orders that start on the same day
    fall in the same split and no future day leaks into training.

    Args:
        df:         clean dispatch-level dataframe
        train_frac: target fraction of orders in train
        val_frac:   target fraction of orders in validation; the rest is test

    Returns:
        Dataframe with one row per order: ORDER_NUMBER, FIRST_START, SPLIT.

    Raises:
        ValueError if the fractions are not in (0, 1) or add up to 1 or more.
    '''
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("fractions must be in (0, 1) and add up to less than 1")

    orders = (
        df.groupby("ORDER_NUMBER", as_index=False)["DISPATCH_START_DATE"]
        .min()
        .rename(columns={"DISPATCH_START_DATE": "FIRST_START"})
    )
    day = orders["FIRST_START"].dt.normalize()
    cum = day.value_counts().sort_index().cumsum() / len(orders)

    # First day at which the cumulative share reaches the target.
    cut_val = cum.index[cum.searchsorted(train_frac)]
    cut_test = cum.index[cum.searchsorted(train_frac + val_frac)]

    orders["SPLIT"] = "test"
    orders.loc[day < cut_test, "SPLIT"] = "validation"
    orders.loc[day < cut_val, "SPLIT"] = "train"
    print(f"corte validation: {cut_val.date()}  corte test: {cut_test.date()}")
    return orders


def summarize_dh(*, df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    '''
    Count deadhead dispatches, defined as LOADED_MILES == 0.

    DH dispatches are split into those that moved empty (EMPTY_MILES > 0) and
    those with zero total miles. Empty miles recorded inside loaded dispatches
    are reported separately because this definition does not count them as DH.

    Args:
        df: dispatch-level dataframe
        by: optional column to group by, e.g. SPLIT or ANIO

    Returns:
        Dataframe with DH counts, shares and miles per group.

    Raises:
        KeyError if the grouping column does not exist.
    '''
    if by is not None and by not in df.columns:
        raise KeyError(by)

    d = df.assign(
        DH=df["LOADED_MILES"].eq(0),
        DH_CON_MOV=df["LOADED_MILES"].eq(0) & df["EMPTY_MILES"].gt(0),
        DH_SIN_MOV=df["LOADED_MILES"].eq(0) & df["EMPTY_MILES"].eq(0),
        VACIO_EN_CARGADO=df["LOADED_MILES"].gt(0) & df["EMPTY_MILES"].gt(0),
    )
    d["EMPTY_DH"] = d["EMPTY_MILES"].where(d["DH"], 0)
    keys = [by] if by else (lambda _: "total")

    g = d.groupby(keys)
    out = pd.DataFrame({
        "despachos": g.size(),
        "dh": g["DH"].sum(),
        "dh_con_millas_vacias": g["DH_CON_MOV"].sum(),
        "dh_sin_movimiento": g["DH_SIN_MOV"].sum(),
        "cargados_con_millas_vacias": g["VACIO_EN_CARGADO"].sum(),
        "millas_vacias_total": g["EMPTY_MILES"].sum(),
        "millas_vacias_en_dh": g["EMPTY_DH"].sum(),
    })
    out["pct_despachos_dh"] = (100 * out["dh"] / out["despachos"]).round(2)
    out["pct_millas_vacias_en_dh"] = (100 * out["millas_vacias_en_dh"] / out["millas_vacias_total"]).round(2)

    # Order level: orders made only of DH dispatches vs orders with at least one.
    per_order = d.groupby(keys + ["ORDER_NUMBER"] if by else ["ORDER_NUMBER"])["DH"].agg(["all", "any"])
    lvl = per_order.groupby(level=0) if by else per_order.groupby(lambda _: "total")
    out["ordenes"] = lvl.size()
    out["ordenes_solo_dh"] = lvl["all"].sum()
    out["ordenes_con_algun_dh"] = lvl["any"].sum()
    return out.reset_index(names=by or "grupo")


def main() -> None:
    '''
    Run cleaning, split and DH summaries and write the outputs next to the raw file.

    Args:
        none

    Returns:
        None.

    Raises:
        FileNotFoundError if the raw CSV is not in the working folder.
    '''
    folder = Path(__file__).resolve().parent
    raw = load_raw(path=folder / RAW_FILE)

    print("DH en base cruda (todos los estatus):")
    print(summarize_dh(df=raw).T.to_string(), "\n")

    clean, log = clean_orders(df=raw)
    print(log.to_string(index=False), "\n")

    split = temporal_split(df=clean)
    print(split["SPLIT"].value_counts(normalize=True).round(4).to_string(), "\n")

    clean = clean.merge(split[["ORDER_NUMBER", "SPLIT"]], on="ORDER_NUMBER", how="left")
    clean["ANIO"] = clean["DISPATCH_START_DATE"].dt.year

    dh_total = pd.concat([summarize_dh(df=clean), summarize_dh(df=clean, by="SPLIT").rename(columns={"SPLIT": "grupo"})])
    dh_anio = summarize_dh(df=clean, by="ANIO")
    print(dh_total.T.to_string(), "\n")
    print(dh_anio.T.to_string())

    split.to_csv(folder / "split_ordenes.csv", index=False)
    log.to_csv(folder / "exclusiones_v2.csv", index=False)
    dh_total.to_csv(folder / "dh_resumen.csv", index=False)
    dh_anio.to_csv(folder / "dh_por_anio.csv", index=False)


if __name__ == "__main__":
    main()

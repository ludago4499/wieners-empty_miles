'''
Build the feature table for the empty-miles network from the merged database.

Cities are used without their state (approximation agreed by the team). Context
features describe the previous dispatch of the same tractor, taken from the full
merged base (any status, total miles > 0), and are attached to the clean rows.

Usage:
    python preparar_dataset_nn.py MERGED_FULL MERGED_CLEAN OUTPUT_PARQUET
'''

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_KM = 6371.0


def haversine_km(
    *,
    lat1: pd.Series,
    lon1: pd.Series,
    lat2: pd.Series,
    lon2: pd.Series,
) -> pd.Series:
    '''
    Great-circle distance between two sets of points.

    Args:
        lat1: latitude of the first points in degrees
        lon1: longitude of the first points in degrees
        lat2: latitude of the second points in degrees
        lon2: longitude of the second points in degrees

    Returns:
        Distance in kilometers, missing where any coordinate is missing.

    Raises:
        None.
    '''
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def previous_dispatch(*, full: pd.DataFrame) -> pd.DataFrame:
    '''
    Describe the previous dispatch of the same tractor for every row.

    Args:
        full: merged base before cleaning

    Returns:
        Dataframe indexed by SOURCE_ROW with PREV_DEST, PREV_TIPO, DIAS_LIBRE,
        PREV_LAT, PREV_LON and ES_PRIMERO.

    Raises:
        KeyError if a required column is missing.
    '''
    f = full[full["TOTAL_MILES"] > 0].sort_values(
        ["TRACTOR_NUMBER", "DISPATCH_START_DATE", "DISPATCH_END_DATE", "SOURCE_ROW"]
    )
    g = f.groupby("TRACTOR_NUMBER", sort=False)
    out = pd.DataFrame(index=f["SOURCE_ROW"].to_numpy())
    out["PREV_DEST"] = g["DESTINATION_CITY"].shift(1).to_numpy()
    first = g.cumcount().eq(0).to_numpy()
    prev_dh = f["IS_DEADHEAD_ORDER"].fillna(False).astype(bool).groupby(f["TRACTOR_NUMBER"]).shift(1).fillna(False).astype(bool).to_numpy()
    out["PREV_TIPO"] = np.where(first, "NONE", np.where(prev_dh, "DH", "COM"))
    prev_end = g["DISPATCH_END_DATE"].shift(1)
    out["DIAS_LIBRE"] = (f["DISPATCH_START_DATE"] - prev_end).dt.days.to_numpy()
    out["PREV_LAT"] = g["DESTINATION_LAT"].shift(1).to_numpy()
    out["PREV_LON"] = g["DESTINATION_LON"].shift(1).to_numpy()
    out["ES_PRIMERO"] = g.cumcount().eq(0).astype(int).to_numpy()
    return out


def build(*, full: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    '''
    Build the model table with identifiers, split, targets and all candidate features.

    Args:
        full:  merged base before cleaning
        clean: clean merged base with SPLIT

    Returns:
        Dataframe with one row per clean dispatch.

    Raises:
        KeyError if a required column is missing.
    '''
    prev = previous_dispatch(full=full)
    d = clean.join(prev, on="SOURCE_ROW")
    t = pd.DataFrame({
        "SOURCE_ROW": d["SOURCE_ROW"],
        "ORDER_NUMBER": d["ORDER_NUMBER"],
        "SPLIT": d["SPLIT"],
        "EMPTY_MILES": d["EMPTY_MILES"].astype("float32"),
        "LOADED_MILES": d["LOADED_MILES"].astype("float32"),
        "IS_DH": d["IS_DEADHEAD_ORDER"].fillna(False).astype(bool),
        # categorical (cities without state)
        "NORTHBOUND_SOUTHBOUND_TYPE": d["NORTHBOUND_SOUTHBOUND_TYPE"],
        "LINE_OF_BUSINESS": d["LINE_OF_BUSINESS"],
        "C_O": d["ORIGIN_CITY"],
        "C_D": d["DESTINATION_CITY"],
        "SHIPPER_CODE": d["SHIPPER_CODE"],
        "TRUCK_TERMINAL": d["TRUCK_TERMINAL"],
        "TRUCK_DIVISION": d["TRUCK_DIVISION"],
        "DISPATCH_TERMINAL_LINE_OF_BUSINESS": d["DISPATCH_TERMINAL_LINE_OF_BUSINESS"],
        "PREV_DEST": d["PREV_DEST"],
        "PREV_TIPO": d["PREV_TIPO"],
        "REQUIRED_DELIVERY_FLAG": d["REQUIRED_DELIVERY_FLAG"].astype("string").str.strip().replace("", pd.NA),
        # numeric
        "DISPATCH_SEQUENCE": d["DISPATCH_SEQUENCE"].astype("float32"),
        "START_MONTH": d["DISPATCH_START_DATE"].dt.month.astype("float32"),
        "START_DOW": d["DISPATCH_START_DATE"].dt.dayofweek.astype("float32"),
        "DIAS_LIBRE": d["DIAS_LIBRE"].clip(lower=0, upper=30).astype("float32"),
        "MISMA_CIUDAD_PREV": (d["PREV_DEST"] == d["ORIGIN_CITY"]).astype("float32"),
        "ES_PRIMERO": d["ES_PRIMERO"].fillna(1).astype("float32"),
        "CONTEXTO_VALIDO": d["PREV_DEST"].notna().astype("float32"),
        "IS_DH_NUM": d["IS_DEADHEAD_ORDER"].fillna(False).astype("float32"),
    })
    t["DIAS_LIBRE"] = t["DIAS_LIBRE"].fillna(30)

    dist_od = haversine_km(lat1=d["ORIGIN_LAT"], lon1=d["ORIGIN_LON"], lat2=d["DESTINATION_LAT"], lon2=d["DESTINATION_LON"])
    dist_prev = haversine_km(lat1=d["PREV_LAT"], lon1=d["PREV_LON"], lat2=d["ORIGIN_LAT"], lon2=d["ORIGIN_LON"])
    t["DIST_OD_KM"] = np.log1p(dist_od.fillna(0)).astype("float32")
    t["DIST_PREV_KM"] = np.log1p(dist_prev.fillna(0)).astype("float32")
    t["GEO_OD_OK"] = dist_od.notna().astype("float32")
    t["GEO_PREV_OK"] = dist_prev.notna().astype("float32")

    start = d["DISPATCH_START_DATE"]
    def ts(col: str) -> pd.Series:
        # sentinel dates such as 9999-12-31 mean no window
        txt = d[col].astype("string")
        txt = txt.where(txt.str[:4].between("2000", "2030"))
        return pd.to_datetime(txt, errors="coerce").astype("datetime64[ns]")

    start = start.astype("datetime64[ns]")
    ep, lp = ts("EARLY_PICKUP_TIMESTAMP"), ts("LATE_PICKUP_TIMESTAMP")
    ed, ld = ts("EARLY_DELIVERY_TIMESTAMP"), ts("LATE_DELIVERY_TIMESTAMP")
    hours = lambda x: x.dt.total_seconds() / 3600
    t["PICKUP_WIN_H"] = np.log1p(hours(lp - ep).clip(lower=0, upper=24 * 14)).fillna(0).astype("float32")
    t["DELIV_WIN_H"] = np.log1p(hours(ld - ed).clip(lower=0, upper=24 * 14)).fillna(0).astype("float32")
    t["PICKUP_TO_DELIV_H"] = np.log1p(hours(ed - ep).clip(lower=0, upper=24 * 30)).fillna(0).astype("float32")
    t["PICKUP_VS_START_D"] = ((ep.dt.normalize() - start).dt.days.clip(lower=-15, upper=15)).fillna(0).astype("float32")
    t["WIN_OK"] = ep.notna().astype("float32")
    return t.reset_index(drop=True)


def main(*, full_path: Path, clean_path: Path, out_path: Path) -> None:
    '''
    Read both merged files, build the table and save it.

    Args:
        full_path:  base_fusionada.parquet
        clean_path: base_fusionada_limpia.parquet
        out_path:   output parquet

    Returns:
        None.

    Raises:
        FileNotFoundError if an input does not exist.
    '''
    for p in [full_path, clean_path]:
        if not p.exists():
            raise FileNotFoundError(p)
    t = build(full=pd.read_parquet(full_path), clean=pd.read_parquet(clean_path))
    t.to_parquet(out_path, index=False)
    print(t.shape)
    print(t.groupby("SPLIT").size().to_string())
    print(t.isna().mean().round(3)[lambda s: s > 0].to_string())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(full_path=Path(sys.argv[1]), clean_path=Path(sys.argv[2]), out_path=Path(sys.argv[3]))

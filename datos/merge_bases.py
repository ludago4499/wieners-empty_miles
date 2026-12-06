'''
Merge the previous Transmex database with the November 17 masked extract.

The previous database (p0_01_base_tipada.parquet, same rows and order as
data.csv) is the base: it keeps its real identifiers, its miles and the
original IS_DEADHEAD_ORDER flag. The November 17 extract contributes only the
columns the previous database does not have. Rows are paired in three steps:

1. Sequence alignment of both files on fields that are not masked
   (dispatch number, status, dates, direction, line of business, zero-mile flags).
2. The aligned pairs are used to learn a masked -> real dictionary for each
   masked column (orders, tractors, trailers, cities, states, shippers, terminals).
3. Every row of the extract is decoded and joined to the base by
   (real order, dispatch number); a pair is kept only if dates, status, tractor,
   origin and destination agree.

Usage:
    python merge_bases.py OLD_PARQUET NEW_CSV LOCATION_KEYS_CSV OUTPUT_DIR
'''

from __future__ import annotations

import difflib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MASKED_COLS = [
    "ORDER_NUMBER", "TRACTOR_NUMBER", "TRAILER_NUMBER", "ORIGIN_CITY", "ORIGIN_STATE",
    "DESTINATION_CITY", "DESTINATION_STATE", "SHIPPER_CODE", "TRUCK_TERMINAL",
    "DISPATCH_TERMINAL_LINE_OF_BUSINESS",
]
NEW_ONLY_COLS = [
    "EMPTY_CALL_DATE", "PICKUP_LATITUDE", "PICKUP_LONGITUDE", "EARLY_PICKUP_TIMESTAMP",
    "LATE_PICKUP_TIMESTAMP", "REQUIRED_DELIVERY_FLAG", "EARLY_DELIVERY_TIMESTAMP",
    "LATE_DELIVERY_TIMESTAMP",
]
SIG_COLS = [
    "DISPATCH_NUMBER", "ORDER_STATUS", "DISPATCH_START_DATE", "DISPATCH_END_DATE",
    "NORTHBOUND_SOUTHBOUND_TYPE", "LINE_OF_BUSINESS", "ZERO_FLAGS",
]
CHECK_COLS = ["DISPATCH_START_DATE", "ORDER_STATUS", "TRACTOR_NUMBER", "ORIGIN_CITY", "DESTINATION_CITY"]


def normalize(*, df: pd.DataFrame) -> pd.DataFrame:
    '''
    Put both databases in the same text format for comparison.

    Args:
        df: dispatch-level dataframe from either source

    Returns:
        Copy with stripped strings, integer dispatch numbers, ISO dates and a
        ZERO_FLAGS column marking zero loaded and zero total miles.

    Raises:
        KeyError if a required column is missing.
    '''
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype).startswith("str"):
            out[col] = out[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    out["DISPATCH_NUMBER"] = pd.to_numeric(out["DISPATCH_NUMBER"], errors="coerce").astype("Int64")
    for col in ["DISPATCH_START_DATE", "DISPATCH_END_DATE"]:
        out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
    out["ZERO_FLAGS"] = out["LOADED_MILES"].eq(0).astype(int).astype(str) + out["TOTAL_MILES"].eq(0).astype(int).astype(str)
    return out


def signature(*, df: pd.DataFrame, cols: list[str]) -> list[str]:
    '''
    Build one text key per row from the given columns.

    Args:
        df:   normalized dataframe
        cols: columns that form the key

    Returns:
        List with one key per row, in row order.

    Raises:
        KeyError if a column is missing.
    '''
    parts = df[cols].astype("string").fillna("NA")
    key = parts[cols[0]]
    for col in cols[1:]:
        key = key + "|" + parts[col]
    return key.tolist()


def align_rows(*, old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    '''
    Pair rows of both files by sequence alignment on unmasked fields.

    Args:
        old: normalized previous database
        new: normalized November 17 extract

    Returns:
        Dataframe with columns OLD_ROW and NEW_ROW for every aligned pair.

    Raises:
        ValueError if no rows can be aligned.
    '''
    matcher = difflib.SequenceMatcher(
        None, signature(df=old, cols=SIG_COLS), signature(df=new, cols=SIG_COLS), autojunk=False,
    )
    pairs = [(b.a + k, b.b + k) for b in matcher.get_matching_blocks() for k in range(b.size)]
    if not pairs:
        raise ValueError("no rows could be aligned")
    return pd.DataFrame(pairs, columns=["OLD_ROW", "NEW_ROW"])


def learn_dictionaries(
    *,
    old: pd.DataFrame,
    new: pd.DataFrame,
    pairs: pd.DataFrame,
) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    '''
    Learn a masked -> real dictionary for every masked column.

    Each masked value takes the real value it is paired with most often.

    Args:
        old:   normalized previous database
        new:   normalized November 17 extract
        pairs: aligned row pairs from align_rows

    Returns:
        A tuple with one Series per masked column (index masked, value real)
        and a quality table with the purity of each dictionary.

    Raises:
        KeyError if a masked column is missing.
    '''
    maps: dict[str, pd.Series] = {}
    quality = []
    for col in MASKED_COLS:
        p = pd.DataFrame({
            "m": new[col].to_numpy()[pairs["NEW_ROW"].to_numpy()],
            "r": old[col].to_numpy()[pairs["OLD_ROW"].to_numpy()],
        }).dropna()
        counts = p.value_counts().rename("n").reset_index().sort_values("n", ascending=False)
        best = counts.drop_duplicates("m").set_index("m")
        total = p.groupby("m").size()
        maps[col] = best["r"]
        quality.append({
            "columna": col,
            "ids_enmascarados": new[col].nunique(),
            "ids_decodificados": len(best),
            "pureza_ponderada": round(float((best["n"]).sum() / total.sum()), 5),
        })
    return maps, pd.DataFrame(quality)


def decode(*, new: pd.DataFrame, maps: dict[str, pd.Series]) -> pd.DataFrame:
    '''
    Replace masked identifiers in the extract with their real values.

    Args:
        new:  normalized November 17 extract
        maps: dictionaries from learn_dictionaries

    Returns:
        Copy of the extract with real identifiers (missing where unknown).

    Raises:
        KeyError if a masked column is missing.
    '''
    out = new.copy()
    for col, mapping in maps.items():
        out[col] = out[col].map(mapping)
    return out


def pair_rows(
    *,
    old: pd.DataFrame,
    decoded: pd.DataFrame,
    aligned: pd.DataFrame,
) -> pd.DataFrame:
    '''
    Pair every extract row with a base row and keep only verified pairs.

    Pairs come from the key (real order, dispatch number); rows not paired that
    way fall back to the aligned pair, then to a unique match on decoded
    tractor, dates, dispatch number, cities, shipper and status. A pair from the
    first two routes is verified when start date,
    status, tractor, origin and destination agree.

    Args:
        old:     normalized previous database
        decoded: decoded November 17 extract
        aligned: aligned row pairs from align_rows

    Returns:
        Dataframe with OLD_ROW, NEW_ROW and MATCH_METHOD, one row per verified pair,
        with each OLD_ROW and NEW_ROW used at most once.

    Raises:
        ValueError if the base key (order, dispatch number) is not unique.
    '''
    key = ["ORDER_NUMBER", "DISPATCH_NUMBER"]
    if old.duplicated(key).any():
        raise ValueError("order + dispatch number is not unique in the base")

    a = old[key].reset_index(names="OLD_ROW")
    b = decoded[key].reset_index(names="NEW_ROW").dropna(subset=key)
    b = b[~b.duplicated(key, keep=False)]
    by_key = b.merge(a, on=key)[["OLD_ROW", "NEW_ROW"]].assign(MATCH_METHOD="orden+despacho")
    rest = aligned[~aligned["NEW_ROW"].isin(by_key["NEW_ROW"]) & ~aligned["OLD_ROW"].isin(by_key["OLD_ROW"])]
    cand = pd.concat([by_key, rest.assign(MATCH_METHOD="alineacion")], ignore_index=True)

    ok = np.ones(len(cand), dtype=bool)
    for col in CHECK_COLS:
        x = old[col].to_numpy()[cand["OLD_ROW"].to_numpy()]
        y = decoded[col].to_numpy()[cand["NEW_ROW"].to_numpy()]
        ok &= pd.Series(x).astype("string").eq(pd.Series(y).astype("string")).fillna(False).to_numpy()
    cand = cand[ok].drop_duplicates("OLD_ROW").drop_duplicates("NEW_ROW")

    # Third pass: rows of orders never seen in the alignment, matched on decoded
    # attributes that identify a dispatch without the order number.
    attr = [
        "TRACTOR_NUMBER", "DISPATCH_START_DATE", "DISPATCH_END_DATE", "DISPATCH_NUMBER",
        "ORIGIN_CITY", "DESTINATION_CITY", "SHIPPER_CODE", "ORDER_STATUS", "ZERO_FLAGS",
    ]
    a2 = old.loc[~old.index.isin(cand["OLD_ROW"]), attr].reset_index(names="OLD_ROW").dropna(subset=attr)
    b2 = decoded.loc[~decoded.index.isin(cand["NEW_ROW"]), attr].reset_index(names="NEW_ROW").dropna(subset=attr)
    a2 = a2[~a2.duplicated(attr, keep=False)]
    b2 = b2[~b2.duplicated(attr, keep=False)]
    by_attr = b2.merge(a2, on=attr)[["OLD_ROW", "NEW_ROW"]].assign(MATCH_METHOD="atributos")
    cand = pd.concat([cand, by_attr], ignore_index=True)
    return cand.drop_duplicates("OLD_ROW").drop_duplicates("NEW_ROW").reset_index(drop=True)


def add_coordinates(*, df: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    '''
    Add origin and destination coordinates from the location keys.

    Args:
        df:   merged dataframe with real city and state codes
        keys: Location_Keys table

    Returns:
        Copy with ORIGIN_LAT, ORIGIN_LON, DESTINATION_LAT and DESTINATION_LON in degrees
        (west longitudes negative).

    Raises:
        KeyError if the keys table lacks CITY_CODE, STATE_CODE, LATITUDE or LONGITUDE.
    '''
    k = keys.assign(
        CITY_CODE=keys["CITY_CODE"].astype("string").str.strip(),
        STATE_CODE=keys["STATE_CODE"].astype("string").str.strip(),
    ).drop_duplicates(["CITY_CODE", "STATE_CODE"])[["CITY_CODE", "STATE_CODE", "LATITUDE", "LONGITUDE"]]
    out = df
    for side in ["ORIGIN", "DESTINATION"]:
        out = out.merge(
            k.rename(columns={
                "CITY_CODE": f"{side}_CITY", "STATE_CODE": f"{side}_STATE",
                "LATITUDE": f"{side}_LAT", "LONGITUDE": f"{side}_LON",
            }),
            on=[f"{side}_CITY", f"{side}_STATE"], how="left",
        )
    return out


def main(*, old_path: Path, new_path: Path, keys_path: Path, out_dir: Path) -> None:
    '''
    Build the merged database and write it with a quality report.

    Args:
        old_path:  previous database as parquet (p0_01_base_tipada.parquet)
        new_path:  November 17 extract as CSV
        keys_path: Location_Keys.csv
        out_dir:   folder for the outputs

    Returns:
        None.

    Raises:
        FileNotFoundError if an input file does not exist.
    '''
    for p in [old_path, new_path, keys_path]:
        if not p.exists():
            raise FileNotFoundError(p)
    out_dir.mkdir(parents=True, exist_ok=True)

    old_raw = pd.read_parquet(old_path)
    new_raw = pd.read_csv(new_path, low_memory=False)
    old, new = normalize(df=old_raw), normalize(df=new_raw)

    aligned = align_rows(old=old, new=new)
    maps, quality = learn_dictionaries(old=old, new=new, pairs=aligned)
    decoded = decode(new=new, maps=maps)
    pairs = pair_rows(old=old, decoded=decoded, aligned=aligned)

    extra = new_raw[NEW_ONLY_COLS].copy()
    extra["PICKUP_LATITUDE"] = extra["PICKUP_LATITUDE"].where(extra["PICKUP_LATITUDE"] > 0) / 3600
    extra["PICKUP_LONGITUDE"] = -extra["PICKUP_LONGITUDE"].where(extra["PICKUP_LONGITUDE"] > 0) / 3600
    extra["NEW_ROW"] = np.arange(len(extra))
    miles = new_raw[["EMPTY_MILES", "LOADED_MILES", "TOTAL_MILES"]].add_prefix("NEW_")
    extra = pd.concat([extra, miles], axis=1)

    merged = old_raw.copy()
    merged["OLD_ROW"] = np.arange(len(merged))
    merged = merged.merge(pairs, on="OLD_ROW", how="left").merge(extra, on="NEW_ROW", how="left")
    merged["MATCHED"] = merged["NEW_ROW"].notna()
    merged["MILES_DIFF"] = (merged["NEW_TOTAL_MILES"] - merged["TOTAL_MILES"]).abs()
    merged = merged.drop(columns=["NEW_EMPTY_MILES", "NEW_LOADED_MILES", "NEW_TOTAL_MILES", "OLD_ROW"])
    merged["MATCH_METHOD"] = merged["MATCH_METHOD"].fillna("sin pareja")
    merged["NEW_ROW"] = merged["NEW_ROW"].astype("Int64")

    keys = pd.read_csv(keys_path, low_memory=False)
    norm = normalize(df=old_raw)[["ORIGIN_CITY", "ORIGIN_STATE", "DESTINATION_CITY", "DESTINATION_STATE"]]
    merged = add_coordinates(df=merged.assign(**{c: norm[c] for c in norm.columns}), keys=keys)
    merged = merged.sort_values("SOURCE_ROW").reset_index(drop=True)

    summary = pd.DataFrame([
        {"metrica": "filas base anterior", "valor": len(old_raw)},
        {"metrica": "filas extracto 17 nov", "valor": len(new_raw)},
        {"metrica": "filas alineadas (paso 1)", "valor": len(aligned)},
        {"metrica": "pares verificados", "valor": int(merged["MATCHED"].sum())},
        {"metrica": "  por orden+despacho", "valor": int(merged["MATCH_METHOD"].eq("orden+despacho").sum())},
        {"metrica": "  por alineacion", "valor": int(merged["MATCH_METHOD"].eq("alineacion").sum())},
        {"metrica": "  por atributos", "valor": int(merged["MATCH_METHOD"].eq("atributos").sum())},
        {"metrica": "filas base sin pareja", "valor": int((~merged["MATCHED"]).sum())},
        {"metrica": "pares con millas iguales", "valor": int(merged["MILES_DIFF"].eq(0).sum())},
        {"metrica": "pares con |dif millas| <= 1", "valor": int(merged["MILES_DIFF"].le(1).sum())},
        {"metrica": "origen con coordenadas", "valor": int(merged["ORIGIN_LAT"].notna().sum())},
        {"metrica": "destino con coordenadas", "valor": int(merged["DESTINATION_LAT"].notna().sum())},
    ])
    print(summary.to_string(index=False))
    print(quality.to_string(index=False))

    merged.to_parquet(out_dir / "base_fusionada.parquet", index=False)
    summary.to_csv(out_dir / "fusion_resumen.csv", index=False)
    quality.to_csv(out_dir / "fusion_diccionarios.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(old_path=Path(sys.argv[1]), new_path=Path(sys.argv[2]), keys_path=Path(sys.argv[3]), out_dir=Path(sys.argv[4]))

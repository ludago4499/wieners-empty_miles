'''
Clean the merged database, split it 80/10/10 by order and summarize deadhead.

Cleaning (same rules as split_y_dh.py):
    1. dispatches with TOTAL_MILES == 0 are dropped one by one, so an order loses
       only those rows and disappears only if all its dispatches had 0 miles;
    2. an order is dropped whole if any remaining dispatch is not status E, or has
       a missing date or an end before its start.

Deadhead uses the original IS_DEADHEAD_ORDER flag of the previous database.

Usage:
    python limpiar_fusion.py MERGED_PARQUET OUTPUT_DIR
'''

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from split_y_dh import clean_orders, temporal_split


def summarize_flag_dh(*, df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    '''
    Summarize deadhead using IS_DEADHEAD_ORDER and compare it with LOADED_MILES == 0.

    Args:
        df: clean merged dataframe
        by: optional column to group by, e.g. SPLIT

    Returns:
        Dataframe with dispatch and order counts, DH shares and empty miles per group.

    Raises:
        KeyError if IS_DEADHEAD_ORDER or the grouping column is missing.
    '''
    if "IS_DEADHEAD_ORDER" not in df.columns or (by is not None and by not in df.columns):
        raise KeyError("missing IS_DEADHEAD_ORDER or grouping column")
    d = df.assign(
        DH=df["IS_DEADHEAD_ORDER"].fillna(False).astype(bool),
        L0=df["LOADED_MILES"].eq(0),
    )
    d["EMPTY_DH"] = d["EMPTY_MILES"].where(d["DH"], 0)
    keys = [by] if by else (lambda _: "total")
    g = d.groupby(keys)
    out = pd.DataFrame({
        "despachos": g.size(),
        "dh_flag": g["DH"].sum(),
        "cargadas_0": g["L0"].sum(),
        "dh_flag_y_cargadas_0": g.apply(lambda x: (x["DH"] & x["L0"]).sum(), include_groups=False),
        "dh_flag_con_carga": g.apply(lambda x: (x["DH"] & ~x["L0"]).sum(), include_groups=False),
        "cargadas_0_sin_flag": g.apply(lambda x: (~x["DH"] & x["L0"]).sum(), include_groups=False),
        "millas_vacias_total": g["EMPTY_MILES"].sum(),
        "millas_vacias_en_dh": g["EMPTY_DH"].sum(),
        "ordenes": g["ORDER_NUMBER"].nunique(),
        "ordenes_dh": g.apply(lambda x: x.loc[x["DH"], "ORDER_NUMBER"].nunique(), include_groups=False),
        "con_columnas_nuevas": g["MATCHED"].sum(),
    })
    out["pct_despachos_dh"] = (100 * out["dh_flag"] / out["despachos"]).round(2)
    out["pct_millas_vacias_en_dh"] = (100 * out["millas_vacias_en_dh"] / out["millas_vacias_total"]).round(2)
    return out.reset_index(names=by or "grupo")


def main(*, merged_path: Path, out_dir: Path) -> None:
    '''
    Clean, split and summarize the merged database and write the outputs.

    Args:
        merged_path: base_fusionada.parquet from merge_bases.py
        out_dir:     folder for the outputs

    Returns:
        None.

    Raises:
        FileNotFoundError if the merged file does not exist.
    '''
    if not merged_path.exists():
        raise FileNotFoundError(merged_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    merged = pd.read_parquet(merged_path)
    clean, log = clean_orders(df=merged)
    split = temporal_split(df=clean)
    clean = clean.merge(split[["ORDER_NUMBER", "SPLIT"]], on="ORDER_NUMBER", how="left")

    dh = pd.concat([
        summarize_flag_dh(df=clean),
        summarize_flag_dh(df=clean, by="SPLIT").rename(columns={"SPLIT": "grupo"}),
    ])
    print(log.to_string(index=False), "\n")
    print(split["SPLIT"].value_counts().to_string(), "\n")
    print(dh.T.to_string())

    clean.to_parquet(out_dir / "base_fusionada_limpia.parquet", index=False)
    split.to_csv(out_dir / "split_ordenes_fusion.csv", index=False)
    log.to_csv(out_dir / "exclusiones_fusion.csv", index=False)
    dh.to_csv(out_dir / "dh_resumen_fusion.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(merged_path=Path(sys.argv[1]), out_dir=Path(sys.argv[2]))

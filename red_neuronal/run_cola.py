'''
Run this machine's share of the training grid, several runs in parallel.

Every machine runs the same command with its own number. Jobs are ordered by
priority (first one seed of every configuration, then extra seeds) and dealt
round robin across machines, so stopping early still leaves a complete first
pass. Finished runs are skipped, so the command can be restarted safely.

Usage:
    python run_cola.py --maquina 1 --maquinas 6 --procesos 2 --horas 1.5
'''

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from train_nn import RESULTS, all_configs

HERE = Path(__file__).resolve().parent
SEEDS = [42, 7, 123]


def job_list(*, seeds: list[int]) -> list[tuple[str, int]]:
    '''
    Ordered list of (config, seed) jobs for the whole grid.

    Args:
        seeds: seeds in priority order

    Returns:
        Jobs, first all configurations with the first seed, then the next seed.

    Raises:
        None.
    '''
    return [(c, s) for s in seeds for c in all_configs()]


def run_one(
    *,
    config: str,
    seed: int,
    threads: int,
    deadline: float,
    max_min: float,
    extra: list[str],
) -> str:
    '''
    Train one job in a subprocess unless it is done or time is over.

    Args:
        config:   configuration name
        seed:     random seed
        threads:  CPU threads for this run
        deadline: epoch time after which no new job starts
        max_min:  time budget of the run in minutes
        extra:    extra arguments passed to train_nn.py

    Returns:
        Short status line.

    Raises:
        None.
    '''
    run_id = f"{config}_s{seed}"
    if (RESULTS / run_id / "metricas.csv").exists():
        return f"skip {run_id} (ya existe)"
    if time.time() > deadline:
        return f"skip {run_id} (sin tiempo)"
    log = RESULTS / f"{run_id}.log"
    RESULTS.mkdir(exist_ok=True)
    with open(log, "w") as fh:
        code = subprocess.call(
            [sys.executable, str(HERE / "train_nn.py"), "--config", config, "--seed", str(seed),
             "--threads", str(threads), "--max-min", str(max_min), *extra],
            stdout=fh, stderr=subprocess.STDOUT, cwd=HERE,
        )
    return f"{'ok' if code == 0 else 'ERROR'} {run_id} (log: {log.name})"


def main() -> None:
    '''
    Parse arguments and run this machine's jobs with a pool of workers.

    Args:
        none

    Returns:
        None.

    Raises:
        ValueError if the machine number is out of range.
    '''
    ap = argparse.ArgumentParser()
    ap.add_argument("--maquina", type=int, required=True, help="number of this machine, 1..maquinas")
    ap.add_argument("--maquinas", type=int, default=6)
    ap.add_argument("--procesos", type=int, default=2, help="runs in parallel on this machine")
    ap.add_argument("--horas", type=float, default=1.5, help="no new run starts after this time")
    ap.add_argument("--max-min", type=float, default=25.0, help="time budget per run in minutes")
    ap.add_argument("--semillas", default=",".join(map(str, SEEDS)))
    ap.add_argument("--configs", default="", help="comma list to run only these configurations")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    if not 1 <= a.maquina <= a.maquinas:
        raise ValueError("--maquina must be between 1 and --maquinas")

    jobs = job_list(seeds=[int(s) for s in a.semillas.split(",")])
    if a.configs:
        keep = a.configs.split(",")
        jobs = [(c, s) for c, s in jobs if c in keep] if all(c in all_configs() for c in keep) else []
        if not jobs:
            raise ValueError("unknown configuration in --configs")
    mine = [j for i, j in enumerate(jobs) if i % a.maquinas == a.maquina - 1]
    threads = max(1, (os.cpu_count() or 2) // a.procesos)
    deadline = time.time() + a.horas * 3600
    print(f"maquina {a.maquina}/{a.maquinas}: {len(mine)} trabajos, {a.procesos} en paralelo, {threads} hilos cada uno")
    with ThreadPoolExecutor(max_workers=a.procesos) as pool:
        futures = [pool.submit(run_one, config=c, seed=s, threads=threads, deadline=deadline, max_min=a.max_min,
                               extra=["--patience", str(a.patience), "--epochs", str(a.epochs)]) for c, s in mine]
        for f in futures:
            print(time.strftime("%H:%M:%S"), f.result(), flush=True)


if __name__ == "__main__":
    main()

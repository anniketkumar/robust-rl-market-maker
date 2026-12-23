"""Download every day the project uses, and keep one row per second.

About 18 GB passes through, a few days at a time, and about 200 MB stays in data/bars. It can be
stopped and started again: finished days are skipped.
"""

import argparse
import itertools
import multiprocessing

from robust_mm.data.bars import load_bars
from robust_mm.data.splits import ALL_DAYS

SYMBOLS = ("SOLUSDT", "BTCUSDT")


def fetch(job) -> str:
    symbol, day = job
    bars = load_bars(symbol, day)
    return f"{symbol} {day}: {bars['bid'].is_not_null().mean():.2%} of seconds have quotes"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, help="each needs about 3 GB of memory")
    args = parser.parse_args()
    jobs = list(itertools.product(SYMBOLS, ALL_DAYS))
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for i, line in enumerate(pool.imap_unordered(fetch, jobs), 1):
            print(f"[{i}/{len(jobs)}] {line}", flush=True)


if __name__ == "__main__":
    main()

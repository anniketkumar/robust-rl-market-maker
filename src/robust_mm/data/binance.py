"""Free market data from Binance: https://data.binance.vision

Two files describe each day of a futures market. `bookTicker` has every change of the best bid and
ask, and `aggTrades` has every trade. `bookTicker` exists only from 2023-05-16 to 2024-03-30.
"""

import hashlib
import os
import time
import urllib.request
from datetime import date
from pathlib import Path

# Set BINANCE_DATA_URL to use a mirror of the same files.
DEFAULT_URL = "https://data.binance.vision"
KINDS = ("bookTicker", "aggTrades")


def file_url(symbol: str, kind: str, day: date) -> str:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    base = os.environ.get("BINANCE_DATA_URL", DEFAULT_URL)
    return f"{base}/data/futures/um/daily/{kind}/{symbol}/{symbol}-{kind}-{day}.zip"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(symbol: str, kind: str, day: date, folder: Path, attempts: int = 7) -> Path:
    """Download one file and check it against the checksum that Binance publishes."""
    url = file_url(symbol, kind, day)
    for attempt in range(1, attempts + 1):
        try:
            return _download_once(url, folder)
        except OSError as error:  # dropped connections, timeouts and busy servers
            if attempt == attempts:
                raise RuntimeError(f"could not download {url}: {error}") from None
            time.sleep(5 * 2**attempt)  # wait longer each time, as a busy server asks for
    raise ValueError("attempts must be at least 1")


def _download_once(url: str, folder: Path) -> Path:
    with urllib.request.urlopen(url + ".CHECKSUM", timeout=60) as response:
        expected = response.read().decode().split()[0]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / url.rsplit("/", 1)[1]
    part = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    if sha256(part) != expected:
        part.unlink()
        raise ValueError(f"{path.name} does not match its checksum")
    return part.rename(path)

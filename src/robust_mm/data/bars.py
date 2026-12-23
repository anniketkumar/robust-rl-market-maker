"""One row per second from every quote and every trade.

A day has millions of quote updates, and everything later in the project needs only one row per
second. The row for second `t` describes the market just before `t`, so nothing in it comes
from the future. The exceptions are the last two columns, whose names start with `next_`. They say
how far trades reached after `t`, and are only for checking whether a quote would have filled.
"""

import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from robust_mm.data.binance import download

SECONDS = 86_400
DELAY_MS = 100  # a quote decided at `t` reaches the exchange this much later


def read_zip(path: Path, columns: dict[str, pl.DataType]) -> pl.DataFrame:
    with zipfile.ZipFile(path) as z:
        data = z.read(z.namelist()[0])
    return pl.read_csv(data, columns=list(columns), schema_overrides=columns)


def read_quotes(path: Path) -> pl.DataFrame:
    names = ("best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty")
    columns = {"update_id": pl.Int64, "transaction_time": pl.Int64} | dict.fromkeys(
        names, pl.Float64
    )
    return (
        read_zip(path, columns)
        .sort("update_id")
        .select(
            time="transaction_time",
            bid="best_bid_price",
            bid_size="best_bid_qty",
            ask="best_ask_price",
            ask_size="best_ask_qty",
        )
    )


def read_trades(path: Path) -> pl.DataFrame:
    columns = {
        "price": pl.Float64,
        "quantity": pl.Float64,
        "transact_time": pl.Int64,
        "is_buyer_maker": pl.Boolean,
    }
    # If the buyer was the one waiting with a quote, then the seller started the trade.
    return read_zip(path, columns).select(
        "price", "quantity", time="transact_time", buy=~pl.col("is_buyer_maker")
    )


def quote_pressure() -> pl.Expr:
    """How each quote update shifts the balance between buyers and sellers.

    This is order flow imbalance (Cont, Kukanov and Stoikov, 2014). A higher bid, or more size at
    the same bid, counts as buying. The ask works the other way round.
    """
    bid, ask = pl.col("bid"), pl.col("ask")
    size, previous = pl.col("bid_size"), pl.col("bid_size").shift(1)
    from_bid = size * (bid >= bid.shift(1)) - previous * (bid <= bid.shift(1))
    size, previous = pl.col("ask_size"), pl.col("ask_size").shift(1)
    from_ask = size * (ask <= ask.shift(1)) - previous * (ask >= ask.shift(1))
    return (from_bid - from_ask).fill_null(0.0)


def make_bars(quotes: pl.DataFrame, trades: pl.DataFrame, start_ms: int) -> pl.DataFrame:
    """Reduce one day to one row per second. `start_ms` is midnight."""

    def row(offset: int) -> pl.Expr:
        """The first row that may know about an event: the next whole second after it."""
        return ((pl.col("time") - start_ms - offset) // 1000 + 1).alias("second")

    book = (
        quotes.with_columns(row(0), quote_pressure=quote_pressure())
        .group_by("second")
        .agg(pl.col("bid", "bid_size", "ask", "ask_size").last(), pl.col("quote_pressure").sum())
    )
    size, buy = pl.col("quantity"), pl.col("buy")
    traded = (
        trades.with_columns(row(0))
        .group_by("second")
        .agg(
            bought=size.filter(buy).sum(),
            sold=size.filter(~buy).sum(),
            n_trades=pl.len().cast(pl.Float64),
        )
    )
    reach = (
        trades.with_columns(row(DELAY_MS) - 1)
        .group_by("second")
        .agg(
            next_highest_buy=pl.col("price").filter(buy).max(),
            next_lowest_sell=pl.col("price").filter(~buy).min(),
        )
    )
    flows = ["quote_pressure", "bought", "sold", "n_trades"]
    return (
        pl.DataFrame({"second": pl.arange(0, SECONDS, eager=True, dtype=pl.Int64)})
        .join(book, on="second", how="left")
        .join(traded, on="second", how="left")
        .join(reach, on="second", how="left")
        .sort("second")
        .with_columns(
            pl.col("bid", "bid_size", "ask", "ask_size").forward_fill(),
            pl.col(flows).fill_null(0.0),
        )
    )


def load_bars(symbol: str, day: date, folder: Path = Path("data")) -> pl.DataFrame:
    """One day of bars. The first call downloads the day, and later calls read the saved bars."""
    saved = folder / "bars" / f"{symbol}-{day}.parquet"
    if not saved.exists():
        quotes, trades = (
            download(symbol, kind, day, folder / "raw") for kind in ("bookTicker", "aggTrades")
        )
        start = datetime(day.year, day.month, day.day, tzinfo=UTC)
        bars = make_bars(read_quotes(quotes), read_trades(trades), int(start.timestamp() * 1000))
        saved.parent.mkdir(parents=True, exist_ok=True)
        part = saved.with_suffix(".part")
        bars.write_parquet(part)
        part.rename(saved)
        quotes.unlink()
        trades.unlink()
    return pl.read_parquet(saved)

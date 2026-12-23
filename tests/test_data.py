import hashlib
import io
import zipfile
from datetime import date

import numpy as np
import polars as pl
import pytest

from robust_mm.data import binance, splits
from robust_mm.data.bars import SECONDS, make_bars, quote_pressure, read_trades
from robust_mm.data.features import HORIZONS, SLOW, make_samples, past_sum


def quotes(rows):
    names = ["time", "bid", "bid_size", "ask", "ask_size"]
    return pl.DataFrame(rows, schema=names, orient="row").cast({"time": pl.Int64})


def trades(rows):
    return pl.DataFrame(rows, schema=["price", "quantity", "time", "buy"], orient="row")


def fake_bars(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    mid = 60 + 0.01 * np.cumsum(rng.standard_normal(n))
    return pl.DataFrame(
        {
            "second": np.arange(n),
            "bid": mid - 0.001,
            "ask": mid + 0.001,
            "bid_size": rng.uniform(1, 50, n),
            "ask_size": rng.uniform(1, 50, n),
            "bought": rng.exponential(10, n),
            "sold": rng.exponential(10, n),
            "quote_pressure": rng.standard_normal(n),
        }
    )


def test_a_row_holds_only_what_happened_before_its_second():
    book = quotes([(1500, 10.0, 1.0, 11.0, 1.0), (2000, 12.0, 1.0, 13.0, 1.0)])
    traded = trades([(11.0, 2.0, 1999, True), (12.0, 3.0, 2000, False)])
    bars = make_bars(book, traded, start_ms=0)
    assert len(bars) == SECONDS
    assert bars["bid"][:4].to_list() == [None, None, 10.0, 12.0]
    assert bars["bought"][:4].to_list() == [0, 0, 2.0, 0]
    assert bars["sold"][:4].to_list() == [0, 0, 0, 3.0]
    assert bars["bid"][-1] == 12.0  # the last quote stays until a new one comes


def test_the_reach_of_later_trades_starts_after_the_delay():
    book = quotes([(0, 10.0, 1.0, 11.0, 1.0)])
    traded = trades([(20.0, 1.0, 5099, True), (15.0, 1.0, 5100, True), (16.0, 1.0, 6099, True)])
    reach = make_bars(book, traded, start_ms=0)["next_highest_buy"]
    assert reach[4:7].to_list() == [20.0, 16.0, None]


def test_quote_pressure_signs():
    book = quotes(
        [
            (0, 10.0, 5.0, 11.0, 5.0),
            (1, 10.0, 8.0, 11.0, 5.0),  # three more at the bid: buying
            (2, 10.0, 8.0, 11.0, 9.0),  # four more at the ask: selling
            (3, 10.5, 2.0, 11.0, 9.0),  # a higher bid of size two: buying
        ]
    )
    assert book.select(quote_pressure()).to_series().to_list() == [0, 3, -4, 2]


def test_past_sum():
    np.testing.assert_allclose(past_sum(np.arange(5.0), 2), [0, 1, 3, 5, 7])


def test_features_do_not_know_the_future_and_targets_are_the_future():
    bars, other = fake_bars(0), fake_bars(1)
    cut = 1500
    before = make_samples(bars, other)

    def scramble(b, seed):
        return pl.concat([b[:cut], fake_bars(seed)[cut:]])

    after = make_samples(scramble(bars, 2), scramble(other, 3))
    np.testing.assert_array_equal(before.features[: cut - SLOW], after.features[: cut - SLOW])
    assert not np.allclose(before.features[cut - SLOW], after.features[cut - SLOW])

    mid = ((bars["bid"] + bars["ask"]) / 2).to_numpy()
    for i, h in enumerate(HORIZONS):
        assert before.target[7, i] == pytest.approx(1e4 * np.log(mid[SLOW + 7 + h] / mid[SLOW + 7]))


def test_days_are_in_order_and_do_not_overlap():
    assert list(splits.ALL_DAYS) == sorted(set(splits.ALL_DAYS))
    assert len(splits.ALL_DAYS) == 56


def serve(monkeypatch, content, checksum):
    def urlopen(url, timeout):
        return io.BytesIO(f"{checksum}  file.zip".encode() if url.endswith("CHECKSUM") else content)

    monkeypatch.setattr(binance.urllib.request, "urlopen", urlopen)


def test_download_checks_the_file(monkeypatch, tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(
            "trades.csv",
            "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
            "1,56.8,19.0,1,1,1700006400030,true\n",
        )
    content = buffer.getvalue()
    serve(monkeypatch, content, hashlib.sha256(content).hexdigest())
    path = binance.download("SOLUSDT", "aggTrades", date(2023, 11, 15), tmp_path)
    assert read_trades(path)["buy"].to_list() == [False]

    serve(monkeypatch, content + b"damaged", hashlib.sha256(content).hexdigest())
    with pytest.raises(ValueError, match="checksum"):
        binance.download("SOLUSDT", "aggTrades", date(2023, 11, 16), tmp_path)
    assert not list(tmp_path.glob("*16*"))

"""Which days each stage may use. They are in time order, so no model learns from its own future.

Settings are chosen on the validation days. The test days are for the final numbers only. The
later days, three months on, show whether a forecast still works in a different market.
"""

from datetime import date, timedelta


def _days(first: date, last: date) -> tuple[date, ...]:
    return tuple(first + timedelta(days=i) for i in range((last - first).days + 1))


TRAIN = _days(date(2023, 11, 1), date(2023, 11, 28))
VALIDATION = _days(date(2023, 11, 29), date(2023, 12, 5))
TEST = _days(date(2023, 12, 6), date(2023, 12, 19))
LATER = _days(date(2024, 3, 18), date(2024, 3, 24))
ALL_DAYS = TRAIN + VALIDATION + TEST + LATER

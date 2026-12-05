"""Time expressions resolve against the question date."""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.temporal_query import parse  # noqa: E402

AS_OF = datetime(2023, 6, 14, 15, 0, tzinfo=timezone.utc)


def d(y, m, day):
    return datetime(y, m, day, tzinfo=timezone.utc)


def test_relative_windows():
    assert parse("what did I eat yesterday?", AS_OF).window == (d(2023, 6, 13), d(2023, 6, 14))
    w = parse("what concert did I go to two weeks ago?", AS_OF).window
    assert w[0] <= d(2023, 5, 31) < w[1]
    w = parse("where did I travel 3 months ago", AS_OF).window
    assert w[0] <= d(2023, 3, 16) < w[1]
    w = parse("what did I buy last week", AS_OF).window
    assert w[0] <= d(2023, 6, 9) and w[1] == d(2023, 6, 14)


def test_month_and_dates():
    assert parse("what did I do in May?", AS_OF).window == (d(2023, 5, 1), d(2023, 6, 1))
    assert parse("trips in December", AS_OF).window == (d(2022, 12, 1), d(2023, 1, 1))  # most recent December
    assert parse("what happened in March 2021", AS_OF).window == (d(2021, 3, 1), d(2021, 4, 1))
    w = parse("what did I do on March 5", AS_OF).window
    assert w[0] <= d(2023, 3, 5) < w[1]
    assert parse("since April how many books", AS_OF).window == (d(2023, 4, 1), d(2023, 6, 15))


def test_latest_and_earliest():
    assert parse("How many Instagram followers do I currently have?", AS_OF).latest
    assert parse("What is my latest score?", AS_OF).latest
    assert parse("When did I first start running?", AS_OF).earliest
    i = parse("What is my favorite color?", AS_OF)
    assert not i.any

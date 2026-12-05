"""Time expressions in a memory query, resolved against the moment the question is asked (as_of).

parse(query, as_of) → TemporalIntent:
  window   (start, end) datetimes the question points at: "yesterday", "last week", "3 months ago",
           "in May", "in May 2023", "this year", "on March 5"
  latest   the question wants the CURRENT state ("currently", "now", "latest", "most recent", "still")
  earliest the question wants the FIRST occurrence ("first time", "originally", "initially")

Used by extract to boost memories inside the window and to order relevant memories by recency
(latest) or age (earliest). Pure function; no I/O.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Tuple

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "couple of": 2, "few": 3}
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}

_LATEST = re.compile(r"\b(currently|current|right now|now|latest|most recent(ly)?|these days|nowadays|still|anymore|"
                     r"as of (today|now)|at the moment|lately|recently)\b", re.I)
_EARLIEST = re.compile(r"\b(first time|the first|originally|initially|at first|in the beginning|earliest|"
                       r"(?:i|we|you) first|first (?:start(?:ed)?|began|met|got|tried|bought|visited|learned|joined))\b", re.I)
_AGO = re.compile(r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple of|few)\s+"
                  r"(day|week|month|year)s?\s+ago\b", re.I)
_LAST = re.compile(r"\b(last|past|previous)\s+(week|month|year|weekend)\b", re.I)
_THIS = re.compile(r"\bthis\s+(week|month|year|weekend)\b", re.I)
_MONTH = re.compile(r"\b(?:in|during|on|since|from|by|of)\s+(" + "|".join(sorted(MONTHS, key=len, reverse=True)) +
                    r")\.?(?:\s+(\d{1,2})(?:st|nd|rd|th)?)?(?:,?\s+(\d{4}))?\b", re.I)


@dataclass
class TemporalIntent:
    window: Optional[Tuple[datetime, datetime]] = None
    latest: bool = False
    earliest: bool = False

    @property
    def any(self) -> bool:
        return bool(self.window or self.latest or self.earliest)


def _day(dt: datetime) -> datetime:
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def parse(query: str, as_of: datetime) -> TemporalIntent:
    q = query or ""
    intent = TemporalIntent(latest=bool(_LATEST.search(q)), earliest=bool(_EARLIEST.search(q)))
    today = _day(as_of)

    if re.search(r"\byesterday\b", q, re.I):
        intent.window = (today - timedelta(days=1), today)
    elif re.search(r"\btoday\b", q, re.I):
        intent.window = (today, today + timedelta(days=1))
    elif (m := _AGO.search(q)):
        n = int(m.group(1)) if m.group(1).isdigit() else _NUM.get(m.group(1).lower(), 1)
        days = n * _UNIT_DAYS[m.group(2).lower()]
        center = today - timedelta(days=days)
        slack = max(1, days // 4)  # "3 months ago" is fuzzy; "2 days ago" is not
        intent.window = (center - timedelta(days=slack), center + timedelta(days=slack + 1))
    elif (m := _LAST.search(q)):
        unit = m.group(2).lower()
        days = 2 if unit == "weekend" else _UNIT_DAYS[unit]
        intent.window = (today - timedelta(days=days * 2 if unit != "weekend" else 9), today)
    elif (m := _THIS.search(q)):
        unit = m.group(1).lower()
        start = {"week": today - timedelta(days=today.weekday()), "weekend": today - timedelta(days=today.weekday()),
                 "month": today.replace(day=1), "year": today.replace(month=1, day=1)}[unit]
        intent.window = (start, today + timedelta(days=1))
    elif (m := _MONTH.search(q)):
        month = MONTHS[m.group(1).lower()]
        year = int(m.group(3)) if m.group(3) else (today.year if month <= today.month else today.year - 1)
        if m.group(2):
            start = datetime(year, month, int(m.group(2)), tzinfo=as_of.tzinfo)
            intent.window = (start - timedelta(days=1), start + timedelta(days=2))
        else:
            start = datetime(year, month, 1, tzinfo=as_of.tzinfo)
            end = datetime(year + (month == 12), (month % 12) + 1, 1, tzinfo=as_of.tzinfo)
            intent.window = (start, end)
        if re.match(r"since|from", m.group(0), re.I):
            intent.window = (intent.window[0], today + timedelta(days=1))
    return intent

"""
speeches.py — Cleaning the BIS central-bank speech collection.

Three problems in the collection, found by checking it against itself:

* Some speeches are posted twice under different BIS URLs (the same text, or
  one speech listed as both a "press conference" and a "release").
* Some listed dates are wrong. Each BIS URL carries its publication date
  (review/rYYMMDD), and a speech is normally published within days, rarely
  more than two years late (Morocco's 2017-18 speeches were posted together in
  2019). A speech listed after its publication, or more than ~2.5 years before
  it, has a typo in its date (e.g. a 2023 Thailand speech listed as 2013); the
  publication date is used instead.
* A few speeches are filed under the wrong speaker and central bank,
  corrected by hand in CORRECTIONS.
"""

import re

import pandas as pd

MAX_PUBLICATION_LAG_DAYS = 900
MAX_WORD_GAP = 3
SNIPPET = slice(200, 3000)  # skips headers that differ between postings of one speech

# url -> corrected fields
CORRECTIONS = {
    # Mark Carney (then Bank of Canada) at the 2012 US Monetary Policy Forum,
    # filed under William C Dudley of the New York Fed.
    "https://www.bis.org/review/r120227c.pdf": {
        "country": "Canada", "speaker": "Mark Carney", "affiliation": "Bank of Canada"},
}


def publication_date(urls):
    """The date in a BIS review URL (review/rYYMMDDa), NaT when absent or
    malformed (a few URLs have a seventh digit, e.g. r1607013a)."""
    digits = pd.Series(urls).str.extract(r"/r(\d{6})(?=[a-z.])")[0]
    return pd.to_datetime(digits, format="%y%m%d", errors="coerce").to_numpy()


def correct_dates(speeches):
    """Replace listed dates that cannot be right by the publication date."""
    speeches = speeches.copy()
    published = pd.Series(publication_date(speeches["url"]), index=speeches.index)
    lag = (published - speeches["date"].dt.normalize()).dt.days
    wrong = (lag < 0) | (lag > MAX_PUBLICATION_LAG_DAYS)
    speeches["date_corrected"] = wrong.fillna(False)
    speeches.loc[speeches["date_corrected"], "date"] = published[speeches["date_corrected"]]
    return speeches


def apply_corrections(speeches, corrections=CORRECTIONS):
    speeches = speeches.copy()
    for url, fields in corrections.items():
        for column, value in fields.items():
            speeches.loc[speeches["url"] == url, column] = value
    return speeches


def drop_duplicates(speeches):
    """One row per speech. Duplicates are the same text (compared on a stretch
    of the body, ignoring case and punctuation), or the same speaker on the
    same day with the same title or a word count within MAX_WORD_GAP (one
    speech reformatted). Different speeches given on one day by one speaker
    can differ by only a few dozen words, so the gap is kept small. The first
    posting is kept."""
    speeches = speeches.sort_values(["date", "url"])
    body = speeches["full_text"].map(lambda t: re.sub(r"\W+", " ", t).lower().strip()[SNIPPET])
    same_text = body.duplicated()
    day = speeches["date"].dt.normalize()
    same_day = pd.Series(False, index=speeches.index)
    for _, group in speeches.groupby([speeches["speaker"], day]):
        rows = list(zip(group["words"], group["title"].str.lower().str.strip()))
        for i in range(1, len(rows)):
            if any(abs(rows[i][0] - w) <= MAX_WORD_GAP or rows[i][1] == t for w, t in rows[:i]):
                same_day[group.index[i]] = True
    return speeches[~(same_text | same_day)]


def clean(speeches):
    """Corrections, then dates, then duplicates (duplicates match on corrected dates)."""
    return drop_duplicates(correct_dates(apply_corrections(speeches)))

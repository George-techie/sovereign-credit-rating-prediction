"""
collect_gdelt_tone.py
---------------------
Builds monthly news tone for the 80 countries from the GDELT 1.0 event files,
and writes:

    data/raw/gdelt/gdelt_tone_monthly.csv   country-month tone, 2011-2025
    data/raw/gdelt/gdelt_tone_annual.csv    the same, by calendar year

Each GDELT event row carries the average tone of the articles reporting it,
the number of those articles, a Goldstein conflict/cooperation score, and the
country where the event took place (FIPS code). Events are assigned to the
country where they took place and to the month of the file: GDELT's monthly
back-files (2011 to March 2013) are organised by event date, and its daily
files (April 2013 on) by the day the articles were collected.

Until 17 February 2015 the files record tone unsigned (0 to 20, never
negative); on 18 February 2015, when GDELT 2.0 launched, tone became signed
and the number of articles covered rose by about 60%. Tone and the negative
share therefore start on 18 February 2015. The Goldstein score and event
counts cover all years, but counts are not comparable across that date.

The GDELT DOC API is not used: it only reaches back to 2017 and rate-limits
heavily. The event files are about 38 GB in all, so each file is downloaded,
summarised and deleted in turn; the per-file summaries are cached in
data/external/gdelt_cache/ (not in git), so an interrupted run resumes where
it stopped.

Run from the repository root:
    python scripts/collect_gdelt_tone.py [--workers 4]
"""

import argparse
import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.countries import FIPS  # noqa: E402

BASE_URL = "https://data.gdeltproject.org/events/"
CACHE_DIR = Path("data/external/gdelt_cache")
OUT_DIR = Path("data/raw/gdelt")
FIRST_YEAR, LAST_YEAR = 2011, 2025
FIRST_DAILY = date(2013, 4, 1)
SIGNED_TONE_FROM = date(2015, 2, 18)
RETRY_WAITS_S = [10, 60, 300]
MAX_FAILURES_IN_A_ROW = 20

# GDELT 1.0 event columns used (0-based).
COL_GOLDSTEIN, COL_ARTICLES, COL_TONE, COL_ACTION_COUNTRY = 30, 33, 34, 51
COUNTRY_BY_FIPS = {code: country for country, code in FIPS.items()}


def file_list():
    """(file name, month) for every GDELT file in the window."""
    files = []
    for year in range(FIRST_YEAR, FIRST_DAILY.year + 1):
        for month in range(1, 13):
            if date(year, month, 1) < FIRST_DAILY:
                files.append((f"{year}{month:02d}.zip", f"{year}-{month:02d}"))
    day = FIRST_DAILY
    while day.year <= LAST_YEAR:
        files.append((f"{day:%Y%m%d}.export.CSV.zip", f"{day:%Y-%m}"))
        day += timedelta(days=1)
    return files


def summarise(content, month):
    """Per-country sums for one zipped event file."""
    totals = []
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        with archive.open(archive.namelist()[0]) as handle:
            chunks = pd.read_csv(
                handle, sep="\t", header=None, quoting=3, chunksize=500_000,
                usecols=[COL_GOLDSTEIN, COL_ARTICLES, COL_TONE, COL_ACTION_COUNTRY],
                dtype={COL_ACTION_COUNTRY: str},
            )
            for chunk in chunks:
                chunk.columns = ["goldstein", "articles", "tone", "fips"]
                chunk = chunk[chunk["fips"].isin(COUNTRY_BY_FIPS)].dropna()
                chunk = chunk.assign(
                    tone_x_articles=chunk["tone"] * chunk["articles"],
                    goldstein_x_articles=chunk["goldstein"] * chunk["articles"],
                    negative_articles=chunk["articles"].where(chunk["tone"] < 0, 0),
                    events=1,
                )
                totals.append(chunk.drop(columns=["tone", "goldstein"]).groupby("fips").sum())
    summary = pd.concat(totals).groupby(level=0).sum().reset_index()
    summary.insert(0, "month", month)
    return summary


def process(name, month):
    """Download, summarise and cache one file; missing days are recorded as empty."""
    path = CACHE_DIR / f"{name}.csv"
    if path.exists():
        return name, "cached"
    for wait in RETRY_WAITS_S + [None]:
        try:
            response = requests.get(BASE_URL + name, timeout=300)
            break
        except requests.RequestException as error:
            if wait is None:
                return name, f"failed ({type(error).__name__}: {error})"[:200]
            time.sleep(wait)
    if response.status_code == 404 or not response.content:
        path.write_text("")
        return name, "missing"
    response.raise_for_status()
    summarise(response.content, month).to_csv(path, index=False)
    return name, "done"


def signed_tone(path):
    """Whether a cached file's tone is on the signed scale (daily files from SIGNED_TONE_FROM)."""
    day = path.name.split(".")[0]
    return len(day) == 8 and day >= f"{SIGNED_TONE_FROM:%Y%m%d}"


def load(path):
    frame = pd.read_csv(path)
    frame["tone_articles"] = frame["articles"]
    if not signed_tone(path):
        frame[["tone_articles", "tone_x_articles", "negative_articles"]] = 0
    return frame


def combine():
    frames = [load(p) for p in sorted(CACHE_DIR.glob("*.csv")) if p.stat().st_size]
    sums = pd.concat(frames).groupby(["fips", "month"]).sum().reset_index()
    sums.insert(0, "country", sums["fips"].map(COUNTRY_BY_FIPS))
    sums["year"] = sums["month"].str[:4].astype(int)

    def rates(df):
        tone_articles = df["tone_articles"].where(df["tone_articles"] > 0)
        return df.assign(
            gdelt_tone=df["tone_x_articles"] / tone_articles,
            gdelt_goldstein=df["goldstein_x_articles"] / df["articles"],
            gdelt_negative_share=df["negative_articles"] / tone_articles,
        ).rename(columns={"events": "gdelt_events", "articles": "gdelt_articles"})

    keep = ["gdelt_tone", "gdelt_goldstein", "gdelt_negative_share",
            "gdelt_events", "gdelt_articles"]
    monthly = rates(sums)[["country", "month"] + keep].sort_values(["country", "month"])
    sum_cols = ["events", "articles", "tone_articles", "tone_x_articles",
                "goldstein_x_articles", "negative_articles"]
    annual = rates(sums.groupby(["country", "year"])[sum_cols].sum().reset_index())
    annual = annual[["country", "year"] + keep].sort_values(["country", "year"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly.round(4).to_csv(OUT_DIR / "gdelt_tone_monthly.csv", index=False)
    annual.round(4).to_csv(OUT_DIR / "gdelt_tone_annual.csv", index=False)
    print(f"{len(monthly)} country-months, {len(annual)} country-years, "
          f"{monthly['country'].nunique()} countries")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="process only the first N files (testing)")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    files = file_list()[: args.limit]
    status, failures_in_a_row = {}, 0
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(process, name, month) for name, month in files]
        for i, job in enumerate(as_completed(jobs), 1):
            name, result = job.result()
            kind = result.split(" ")[0]
            status[kind] = status.get(kind, 0) + 1
            failures_in_a_row = failures_in_a_row + 1 if kind == "failed" else 0
            if kind != "done" and kind != "cached" or i % 100 == 0:
                print(f"[{i}/{len(files)}] {name}: {result}  {status}", flush=True)
            if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                print("Stopping: downloads keep failing. Rerun later to resume.", flush=True)
                for other in jobs:
                    other.cancel()
                sys.exit(1)
    print(status)
    if status.get("failed"):
        print("Some downloads failed; rerun to retry them.")
    combine()


if __name__ == "__main__":
    main()

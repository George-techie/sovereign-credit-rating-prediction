"""
prepare_bis_speeches.py
-----------------------
Selects the central bankers' speeches for the 80 countries, 2011-2025, from
the BIS speech collection, and writes:

    data/external/bis_speeches/speeches_80.parquet         speech texts (not in git)
    data/raw/central_bank_texts/bis_speeches_index.csv     one row per speech, no text
    data/raw/central_bank_texts/bis_speeches_coverage.csv  speeches per country-year

The BIS collects speeches by central bank governors and board members at
https://www.bis.org/cbspeeches/. Its site blocks scripted downloads, so the
collection is read from the copy published on Hugging Face by BIS staff
(tpark-bis/central_bank_speeches, CC BY-NC 4.0), which keeps each speech's
BIS URL, date, speaker and the speaker's central bank. Download it first:

    curl -L -o data/external/bis_speeches/central_bank_speeches.parquet \\
      https://huggingface.co/datasets/tpark-bis/central_bank_speeches/resolve/main/central_bank_speeches.parquet

Speeches are assigned to a country by the speaker's central bank, so
speeches by ECB officials are not assigned to Germany, France or Italy.
Duplicate postings, impossible dates and misfiled speakers are fixed by
src/speeches.py.

Run from the repository root:
    python scripts/prepare_bis_speeches.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.countries import ISO2, REGION  # noqa: E402
from src.speeches import clean  # noqa: E402

SOURCE = Path("data/external/bis_speeches/central_bank_speeches.parquet")
TEXT_OUT = Path("data/external/bis_speeches/speeches_80.parquet")
OUT_DIR = Path("data/raw/central_bank_texts")
FIRST_YEAR, LAST_YEAR = 2011, 2025
COLUMNS = ["url", "date", "title", "speaker", "affiliation", "country_iso2", "full_text"]
COUNTRY_BY_ISO2 = {code: country for country, code in ISO2.items()}


def main():
    speeches = pd.read_parquet(SOURCE, columns=COLUMNS)
    print(f"{len(speeches)} speeches in the collection, "
          f"{speeches['date'].min()} to {speeches['date'].max()}")
    speeches["date"] = pd.to_datetime(speeches["date"])
    speeches["country"] = speeches["country_iso2"].str.upper().map(COUNTRY_BY_ISO2)
    speeches = speeches[speeches["country"].notna() & speeches["full_text"].str.len().gt(0)]
    speeches = speeches.drop_duplicates("url")
    speeches["words"] = speeches["full_text"].str.split().str.len()
    before = len(speeches)
    speeches = clean(speeches)
    print(f"{speeches['date_corrected'].sum()} dates corrected, "
          f"{before - len(speeches)} duplicate postings dropped")
    speeches["year"] = speeches["date"].dt.year
    speeches = speeches[speeches["year"].between(FIRST_YEAR, LAST_YEAR)]
    speeches = speeches.sort_values(["country", "date"])

    TEXT_OUT.parent.mkdir(parents=True, exist_ok=True)
    speeches.drop(columns="country_iso2").to_parquet(TEXT_OUT, index=False)
    index_cols = ["country", "date", "speaker", "affiliation", "title", "words", "url",
                  "date_corrected"]
    speeches[index_cols].to_csv(OUT_DIR / "bis_speeches_index.csv", index=False)

    coverage = (speeches.pivot_table(index="country", columns="year", values="url",
                                     aggfunc="count", fill_value=0)
                .reindex(sorted(ISO2), fill_value=0))
    coverage.insert(0, "region", coverage.index.map(REGION))
    coverage.to_csv(OUT_DIR / "bis_speeches_coverage.csv")

    years = coverage.drop(columns="region")
    print(f"{len(speeches)} speeches for {years.sum(axis=1).gt(0).sum()} of 80 countries")
    print(f"Country-years with at least one speech: "
          f"{years.gt(0).sum().sum()} of {years.size}")
    print("Countries with no speeches:", ", ".join(years.index[years.sum(axis=1) == 0]))


if __name__ == "__main__":
    main()

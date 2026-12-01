"""
collect_cb_statements.py
------------------------
Collects central banks' monetary policy statements (MPC press releases and
similar) from their own websites, for the central banks that the BIS speech
collection misses or covers thinly, and writes:

    data/external/cb_statements/statements.parquet          texts (not in git)
    data/raw/central_bank_texts/cb_statements_index.csv     one row per statement, no text

Where each bank publishes is defined in src/cb_sources.py. Downloaded files
are cached in data/external/cb_statements/files/ (not in git), so a rerun
only fetches new statements. Requests are spaced 2 s apart per bank. Files a
site refuses (HTTP 403, e.g. a Cloudflare check) are taken from the Internet
Archive's Wayback Machine when it holds a copy.

When a listing gives no date, the date is read from the statement's opening
text. Scanned PDFs, which have no text layer, are read with Tesseract OCR
(https://github.com/UB-Mannheim/tesseract/wiki), with French, Portuguese and
Spanish language data in data/external/tessdata/ (from
https://github.com/tesseract-ocr/tessdata); without Tesseract they are kept
with empty text and flagged in the index (ocr = "needed").

Run from the repository root:
    venv/Scripts/python scripts/collect_cb_statements.py [--country Kenya ...]
"""

import argparse
import hashlib
import io
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)  # font warnings would bury real errors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cb_sources import SOURCES, find_date  # noqa: E402

OUT_DIR = Path("data/external/cb_statements")
FILE_DIR = OUT_DIR / "files"
INDEX = Path("data/raw/central_bank_texts/cb_statements_index.csv")
FIRST_YEAR, LAST_YEAR = 2011, 2025
DELAY_S = 2.0
HEADERS = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")}
WAYBACK_WAITS_S = [5, 60, 300]
MIN_TEXT_WORDS = 30  # a PDF with fewer extractable words is treated as scanned
# Language data for OCR (eng, fra, por, spa) from github.com/tesseract-ocr/tessdata;
# used when present, so the Tesseract install itself needs only English.
TESSDATA = Path("data/external/tessdata")
TESSERACT = (shutil.which("tesseract")
             or next((str(p) for p in [Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")]
                      if p.exists()), None))


def fetch(session, url):
    """File bytes, from the cache when already downloaded."""
    path = FILE_DIR / hashlib.sha1(url.encode()).hexdigest()
    if path.exists():
        return path.read_bytes()
    response = session.get(url, timeout=120)
    if response.status_code == 403:  # e.g. a Cloudflare browser check
        content = from_wayback(session, url)
    else:
        response.raise_for_status()
        content = response.content
    path.write_bytes(content)
    time.sleep(DELAY_S)
    return content


def from_wayback(session, url):
    """The latest archived copy in the Internet Archive's Wayback Machine, for
    sites that refuse scripted downloads."""
    response = wayback_get(session, "http://web.archive.org/cdx/search/cdx", params={
        "url": url, "output": "json", "filter": "statuscode:200", "limit": "-1"})
    rows = response.json()[1:] if response.text.strip() else []
    if not rows:
        raise RuntimeError("refused by the site and not in the Wayback Machine")
    timestamp, original = rows[-1][1], rows[-1][2]
    return wayback_get(session, f"http://web.archive.org/web/{timestamp}id_/{original}").content


def wayback_get(session, url, **kwargs):
    """GET from the Wayback Machine, which rate-limits: 5 s between requests,
    and longer waits after a 429."""
    for wait in WAYBACK_WAITS_S:
        time.sleep(wait)
        response = session.get(url, timeout=300, **kwargs)
        if response.status_code != 429:
            response.raise_for_status()
            return response
    response.raise_for_status()


def ocr_pdf(content, language):
    import pypdfium2
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESSERACT
    lang = {"en": "eng", "fr": "fra", "pt": "por", "es": "spa"}[language]
    if TESSDATA.exists():  # not --tessdata-dir: on Windows Tesseract keeps its quotes
        os.environ["TESSDATA_PREFIX"] = str(TESSDATA.resolve())
    pages = pypdfium2.PdfDocument(content)
    return "\n".join(pytesseract.image_to_string(page.render(scale=300 / 72).to_pil(),
                                                 lang=lang)
                     for page in pages)


def extract_text(content, language):
    """(text, ocr status): "" for born-digital text, "done" or "needed" for scans."""
    if content[:5] == b"%PDF-":
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if len(text.split()) >= MIN_TEXT_WORDS:
            return text, ""
        if TESSERACT is None:
            return "", "needed"
        return ocr_pdf(content, language), "done"
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    return main.get_text("\n", strip=True), ""


def collect(country, session):
    try:
        listed = pd.DataFrame(SOURCES[country](session))
    except Exception as error:  # e.g. the site is down; keep what was collected before
        print(f"{country}: listing failed, skipped: {error}")
        return pd.DataFrame()
    if listed.empty:
        print(f"{country}: no statements listed")
        return listed
    listed = listed.drop_duplicates("url")
    if "doc_type" not in listed:
        listed["doc_type"] = "mpc_statement"
    listed["doc_type"] = listed["doc_type"].fillna("mpc_statement")
    # Listed dates outside the window are dropped before downloading;
    # undated statements are downloaded and dated from their text.
    listed = listed[listed["date"].map(lambda d: d is None or pd.isna(d)
                                       or FIRST_YEAR <= d.year <= LAST_YEAR)]
    rows = []
    for row in listed.to_dict("records"):
        try:
            row["text"], row["ocr"] = extract_text(fetch(session, row["url"]), row["language"])
        except Exception as error:  # one bad file should not stop the bank
            print(f"{country}: failed {row['url']}: {error}")
            row["text"], row["ocr"] = "", "failed"
        if row["date"] is None or pd.isna(row["date"]):
            row["date"] = find_date(row["text"][:1500])
        rows.append(row)
    listed = pd.DataFrame(rows)
    undated = listed["date"].isna()
    if undated.any():
        print(f"{country}: {undated.sum()} statements with no date in name or text, dropped:")
        for url in listed.loc[undated, "url"]:
            print("   ", url)
    listed = listed[~undated]
    listed = listed[listed["date"].map(lambda d: FIRST_YEAR <= d.year <= LAST_YEAR)]
    listed["words"] = listed["text"].str.split().str.len()
    print(f"{country}: {len(listed)} statements, {listed['date'].min()} to "
          f"{listed['date'].max()}, median {listed['words'].median():.0f} words, "
          f"{(listed['ocr'] == 'needed').sum()} scanned awaiting OCR, "
          f"{(listed['ocr'] == 'done').sum()} OCR'd")
    return listed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--country", nargs="*", default=sorted(SOURCES))
    args = parser.parse_args()

    FILE_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    # Retries dropped connections and server errors; a 403 or 429 is handled in fetch().
    retry = Retry(total=4, backoff_factor=5, status_forcelist=[500, 502, 503, 504],
                  allowed_methods=None, raise_on_status=False)
    session.mount("http://", HTTPAdapter(max_retries=retry))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    new = pd.concat([collect(c, session) for c in args.country], ignore_index=True)

    store = OUT_DIR / "statements.parquet"
    if store.exists():  # keep countries not collected, or whose listing failed, this run
        old = pd.read_parquet(store)
        collected = set(new["country"]) if not new.empty else set()
        new = pd.concat([old[~old["country"].isin(collected)], new], ignore_index=True)
    new["date"] = pd.to_datetime(new["date"])
    new = new.sort_values(["country", "date"])
    new.to_parquet(store, index=False)
    new.drop(columns="text").to_csv(INDEX, index=False)
    print(new.groupby("country").size().to_string())


if __name__ == "__main__":
    main()

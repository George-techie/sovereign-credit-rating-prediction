"""
cb_sources.py — Where each central bank publishes its monetary policy statements.

Each source function takes a requests session and returns a list of dicts
with country, date (datetime.date), title, url and language ("en", "fr", "pt"
or "es"). The collector (scripts/collect_cb_statements.py) downloads and
extracts the texts. These cover central banks the BIS speech collection
misses or covers thinly; see data/raw/central_bank_texts/bis_speeches_coverage.csv.
"""

import re
import time
from datetime import date
from urllib.parse import urljoin, unquote

from bs4 import BeautifulSoup
from dateutil import parser as dateparser

MONTH_NUMBER = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
YEAR = r"((?:19|20)\d\d)"
MONTH_DAY_YEAR = re.compile(rf"\b{MONTH}\s+{DAY},?\s+{YEAR}", re.I)
DAY_MONTH_YEAR = re.compile(rf"\b{DAY}\s+{MONTH},?\s+{YEAR}", re.I)
MONTH_YEAR = re.compile(rf"\b{MONTH},?\s+{YEAR}|\b{YEAR}\s+{MONTH}", re.I)
NUMERIC = re.compile(r"\b(\d{1,2})[ ./](\d{1,2})[ ./]((?:19|20)\d\d)\b")


def find_date(text):
    """First date in text ('May 3, 2012', '21 dec 2011'); a bare month and year
    ('Sept. 2014') is dated the 1st. None when there is no date."""
    text = unquote(text).replace("_", " ").replace("-", " ")
    try:
        if m := MONTH_DAY_YEAR.search(text):
            return date(int(m[3]), MONTH_NUMBER[m[1].lower()], int(m[2]))
        if m := DAY_MONTH_YEAR.search(text):
            return date(int(m[3]), MONTH_NUMBER[m[2].lower()], int(m[1]))
        if m := MONTH_YEAR.search(text):
            month, year = (m[1], m[2]) if m[1] else (m[4], m[3])
            return date(int(year), MONTH_NUMBER[month.lower()], 1)
        if m := NUMERIC.search(text):  # day first, as these banks write it
            return date(int(m[3]), int(m[2]), int(m[1]))
    except ValueError:  # e.g. day 31 in a 30-day month
        return None
    return None


def without_copies(items):
    """Drop re-uploads that WordPress saved as name-1.pdf, name-2.pdf."""
    seen, out = set(), []
    for item in sorted(items, key=lambda i: i["url"]):
        key = re.sub(r"(-\d)+(?=\.pdf$)", "", item["url"].lower())
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def page_links(session, url):
    """(absolute href, link text) for every link on a page."""
    response = session.get(url, timeout=60)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    return [(urljoin(url, a["href"]), a.get_text(" ", strip=True))
            for a in soup.find_all("a", href=True)]


def kenya(session):
    """Central Bank of Kenya: MPC press releases (PDF), from 2012."""
    out = []
    for href, text in page_links(session, "https://www.centralbank.go.ke/press/"):
        name = unquote(href.rsplit("/", 1)[-1])
        if not href.lower().endswith(".pdf") or "mpc" not in name.lower():
            continue
        out.append({"country": "Kenya", "date": find_date(name) or find_date(text),
                    "title": text or name, "url": href, "language": "en"})
    return out


def nigeria(session):
    """Central Bank of Nigeria: MPC communiqués (PDF), from the site's own JSON listing.

    The listing also holds members' personal statements, and communiqués
    re-posted with those statements; both are left out so every country is
    measured on its official policy statement.
    """
    response = session.get("https://www.cbn.gov.ng/api/GetAllMPC", timeout=60)
    response.raise_for_status()
    out, numbers = [], set()
    docs = sorted(response.json(),
                  key=lambda d: dateparser.parse(d["documentDate"], dayfirst=True))
    for doc in docs:
        title = doc["title"].lower()
        name = doc["link"].rsplit("/", 1)[-1].lower()
        if ("communiq" not in (title + " " + name).replace("comminiq", "communiq")
                or "minutes" in title
                or "personal statement" in title + " " + name or "misrepresentation" in title):
            continue
        # A communiqué is sometimes posted again later; keep the first posting.
        number = re.search(r"communiq\S*\s+no\.?\s*(\d+)", title)
        if number:
            if number[1] in numbers:
                continue
            numbers.add(number[1])
        out.append({"country": "Nigeria",
                    "date": dateparser.parse(doc["documentDate"], dayfirst=True).date(),
                    "title": doc["title"].strip(),
                    "url": urljoin("https://www.cbn.gov.ng/", doc["link"].replace(" ", "%20")),
                    "language": "en"})
    return out


def wordpress_pdfs(session, site, search):
    """Every PDF in a WordPress site's media library matching a search term."""
    items, page = [], 1
    while True:
        response = session.get(f"{site}/wp-json/wp/v2/media", timeout=60, params={
            "search": search, "per_page": 100, "page": page,
            "_fields": "date,title,source_url,mime_type"})
        if response.status_code != 200 or not response.json():
            return items
        items += [i for i in response.json() if i["mime_type"] == "application/pdf"]
        page += 1


def ghana(session):
    """Bank of Ghana: MPC press releases (PDF), from its WordPress media library.

    Upload dates are not statement dates (the archive was re-uploaded in 2020),
    so dates come from the file names.
    """
    out = []
    for item in wordpress_pdfs(session, "https://www.bog.gov.gh", "MPC"):
        url, title = item["source_url"], BeautifulSoup(item["title"]["rendered"], "html.parser").text
        if not re.search(r"press.?release", url + title, re.I):
            continue
        out.append({"country": "Ghana", "date": find_date(title) or find_date(url.rsplit("/", 1)[-1]),
                    "title": title, "url": url, "language": "en"})
    return without_copies(out)


def egypt(session):
    """Central Bank of Egypt: MPC press releases (PDF), year by year from the
    endpoint behind its MPC schedule page."""
    page = "https://www.cbe.org.eg/en/monetary-policy/mpc-meetings-schedule"
    response = session.get(page, timeout=60)
    response.raise_for_status()
    year_ids = re.findall(r'data-mpc-year-id="(\{[0-9A-F-]+\})"', response.text)
    out = []
    for year_id in year_ids:
        response = session.post(
            "https://www.cbe.org.eg/api/sitecore/MPCMeetings/GetMPCMeetingsDetails",
            params={"mpcYearID": year_id, "language": "en"}, data={}, timeout=60,
            headers={"X-Requested-With": "XMLHttpRequest", "Referer": page})
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for meeting in soup.select(".meeting-schedule"):
            title = meeting.find("h3").get_text(" ", strip=True) if meeting.find("h3") else ""
            for a in meeting.find_all("a", href=True):
                if a["href"].lower().endswith(".pdf") and "press release" in a.get_text().lower():
                    out.append({"country": "Egypt", "date": find_date(title), "title": title,
                                "url": urljoin(page, a["href"]), "language": "en"})
    return out


def uganda(session):
    """Bank of Uganda: monetary policy statements (PDF), from the press-release
    archive of its Strapi API. FAQ and "at a glance" summaries are left out."""
    response = session.get("https://bou.or.ug/api/press-release", timeout=120,
                           params={"populate": "pressRelease.items.items.items.file"})
    response.raise_for_status()
    out = []

    def walk(node):
        if isinstance(node, dict):
            title = str(node.get("title", ""))
            if (re.search(r"(monetary[\s_-]+policy|mpc)[\s_-]+statement", title, re.I)
                    and not re.search(r"faq|glance", title, re.I)
                    and isinstance(node.get("file"), dict)):
                url = urljoin("https://bou.or.ug/", node["file"]["url"])
                out.append({"country": "Uganda", "date": find_date(title.replace("-", " ")),
                            "title": title, "url": url, "language": "en"})
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(response.json())
    return out


def zambia(session):
    """Bank of Zambia: bi-annual Monetary Policy Statements (PDF), from the
    publications view of its Drupal API.

    The per-meeting MPC statements are not in the API (only the latest few are
    built into the site's code), so Zambia is measured on the half-yearly
    statement, dated to the first month of the half-year it covers.
    """
    out, titles, page = [], set(), 0
    while True:
        response = session.get("https://www.boz.zm/api/v1/views/publications",
                               params={"page": page}, timeout=60)
        response.raise_for_status()
        if not response.json():
            return out
        for item in response.json():
            title = BeautifulSoup(item["title"], "html.parser").get_text(" ", strip=True)
            link = re.search(r'href="([^"]+\.pdf)"', item["file"], re.I)
            period = re.search(r"(january|july)\s+to\s+(?:june|december)\s+(20\d\d)", title, re.I)
            if ("Bi-Annual" not in item["publication_category"] or not link or not period
                    or title.lower() in titles):
                continue
            titles.add(title.lower())
            out.append({"country": "Zambia",
                        "date": date(int(period[2]), MONTH_NUMBER[period[1][:3].lower()], 1),
                        "title": title, "url": urljoin("https://www.boz.zm/", link[1]),
                        "language": "en", "doc_type": "biannual_policy_statement"})
        page += 1


def botswana(session):
    """Bank of Botswana: MPC decision press releases and the annual Monetary
    Policy Statement (PDFs). The site drops rapid requests, so pages are
    fetched 3 s apart. Setswana versions of English releases are left out."""
    site = "https://www.bankofbotswana.bw"
    out, seen = [], set()
    for page in range(100):
        links = None
        for wait in (0, 15, 60):
            time.sleep(wait)
            try:
                links = page_links(session, f"{site}/press-releases?page={page}")
                break
            except Exception:
                continue
        if links is None:
            raise RuntimeError(f"Bank of Botswana press releases page {page} failed")
        pdfs = [h for h, _ in links if "/press-release-files/" in h and h not in seen]
        if not pdfs:
            break
        seen.update(pdfs)
        for href in pdfs:
            name = unquote(href.rsplit("/", 1)[-1])
            if re.search(r"\bmpc\b|monetary.policy.committee|mpcommittee", name, re.I) \
                    and "pego ya dikgang" not in name.lower():
                out.append({"country": "Botswana", "date": find_date(name), "title": name,
                            "url": href, "language": "en"})
        time.sleep(3)
    for href, text in page_links(session, f"{site}/monetary-policy-statements"):
        year = re.search(r"(20\d\d)", unquote(href))
        if href.strip().lower().endswith(".pdf") and year and "launch" not in href.lower() \
                and re.search(r"monetary.policy.statement|mps", unquote(href), re.I):
            out.append({"country": "Botswana", "date": date(int(year[1]), 2, 1),
                        "title": text or unquote(href.rsplit("/", 1)[-1]), "url": href.strip(),
                        "language": "en", "doc_type": "annual_policy_statement"})
    return out


def mauritius(session):
    """Bank of Mauritius: MPC interest rate decisions (HTML pages), dated from
    their opening line. The Governor's post-meeting press-conference statements
    are left out, so the bank is measured on the MPC's own statement."""
    base = "https://www.bom.mu/monetary-policy/interest-rate-decisions"
    out, seen = [], set()
    for page in range(100):
        links = [(h, t) for h, t in page_links(session, f"{base}?page={page}")
                 if h.startswith(base + "/") and h not in seen]
        if not links:
            return out
        for href, text in links:
            seen.add(href)
            if "post-mpc-meeting-press-conference" not in href:
                out.append({"country": "Mauritius", "date": None, "title": text,
                            "url": href, "language": "en"})
        time.sleep(2)
    return out


def ethiopia(session):
    """National Bank of Ethiopia: MPC press releases (PDF, English versions),
    from its WordPress media library. The MPC was set up in 2024, so there is
    nothing earlier; these uploads are recent, so upload dates are used."""
    out = []
    for item in wordpress_pdfs(session, "https://nbe.gov.et", "MPC"):
        name = item["source_url"].rsplit("/", 1)[-1]
        if re.search(r"_E[_.-]|english", name, re.I) and not re.search(r"amah?ric|_A[_.-]", name, re.I):
            out.append({"country": "Ethiopia", "date": date.fromisoformat(item["date"][:10]),
                        "title": name, "url": item["source_url"], "language": "en"})
    return out


def namibia(session):
    """Bank of Namibia: Monetary Policy Statements and announcements, from its
    yearly media-release pages (attachments, mostly PDF). Each entry ends with
    its release date, which is used."""
    base = "https://www.bon.com.na/Informations/Media/Media-Releases/{}-Media-Releases.aspx"
    out, seen = [], set()
    for year in range(2011, date.today().year + 1):
        try:
            response = session.get(base.format(year), timeout=90)
            response.raise_for_status()
        except Exception:
            continue  # some years have no page
        soup = BeautifulSoup(response.text, "html.parser")
        for a in soup.find_all("a", href=True):
            if "getattachment" not in a["href"] or a["href"] in seen:
                continue
            entry = a.find_parent(["tr", "li", "div"])
            text = entry.get_text(" ", strip=True) if entry else a.get_text(" ", strip=True)
            if not re.search(r"monetary policy (statement|announcement)|\bmpc\b", text, re.I):
                continue
            seen.add(a["href"])
            dates = DAY_MONTH_YEAR.findall(text)
            release = (date(int(dates[-1][2]), MONTH_NUMBER[dates[-1][1].lower()], int(dates[-1][0]))
                       if dates else find_date(text))
            out.append({"country": "Namibia", "date": release, "title": text[:200],
                        "url": urljoin("https://www.bon.com.na/", a["href"]), "language": "en"})
        time.sleep(2)
    return out


SOURCES = {
    "Botswana": botswana,
    "Namibia": namibia,
    "Ethiopia": ethiopia,
    "Mauritius": mauritius,
    "Egypt": egypt,
    "Zambia": zambia,
    "Uganda": uganda,
    "Ghana": ghana,
    "Kenya": kenya,
    "Nigeria": nigeria,
}

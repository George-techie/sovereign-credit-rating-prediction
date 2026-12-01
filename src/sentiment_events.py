"""
sentiment_events.py — Monthly sentiment around dated S&P rating actions.

The yearly sentiment test (src/sentiment.py) has few events: about 46
downgrades in its test years and 6 in the speech sample. This module works at
the country-month level, so every dated S&P action counts, and adds outlook
changes, which are about as frequent as rating changes:

    downgrade          the notch falls during the month
    upgrade            the notch rises
    negative_outlook   the outlook worsens with the rating unchanged
    positive_outlook   the outlook improves with the rating unchanged
    negative_action    a downgrade or a negative outlook change
    positive_action    an upgrade or a positive outlook change

The state of a country in month m is its S&P rating and outlook at the end of
m. Outcomes look forward over months m+1 .. m+h. Tone features use months up
to m only, and are within-country shifts, never levels (a country's average
tone mostly reflects style):

    *_shift   mean over the last 3 months (m-2 .. m) minus the mean over the
              12 months before them (m-14 .. m-3)

News tone comes from the monthly GDELT file and is used only from March 2015
(GDELT's tone scale changed on 18 February 2015). Speech tone is the FinBERT
tone of the cleaned BIS speeches, averaged over speeches, so a window needs
enough speeches to count.
"""

import numpy as np
import pandas as pd

from .annual_panel import OUTLOOK_SCORE
from .ratings import SP_NOTCH

EVENTS = ["downgrade", "upgrade", "negative_outlook", "positive_outlook",
          "negative_action", "positive_action"]
NEWS_START = pd.Period("2015-03", "M")
SHORT, LONG = 3, 12          # months in the recent and reference windows
MIN_SHORT_MONTHS, MIN_LONG_MONTHS = 2, 6
MIN_SHORT_SPEECHES, MIN_LONG_SPEECHES = 2, 4


def monthly_ratings(history, first, last):
    """Notch and outlook score at the end of each month, for every rated country-month."""
    history = history.copy()
    history["month"] = pd.to_datetime(history["date"]).dt.to_period("M")
    history["notch"] = history["rating"].map(SP_NOTCH)
    history["outlook_score"] = history["outlook"].map(OUTLOOK_SCORE).fillna(0)
    # The last action in a month sets the end-of-month state.
    history = history.sort_values(["country", "date"]).groupby(["country", "month"]).last()
    months = pd.period_range(first, last, freq="M")
    frames = []
    for country, actions in history.groupby(level="country"):
        actions = actions.droplevel("country")
        span = pd.period_range(min(actions.index.min(), months[0]), months[-1], freq="M")
        state = actions[["notch", "outlook_score"]].reindex(span).ffill()
        state = state.loc[state.index >= months[0]].dropna(subset=["notch"])
        frames.append(state.assign(country=country).rename_axis("month").reset_index())
    return pd.concat(frames, ignore_index=True)


def add_events(panel, horizons=(3, 6)):
    """Monthly event flags, forward-looking outcomes and the recent-move control."""
    panel = panel.sort_values(["country", "month"]).reset_index(drop=True)
    by_country = panel.groupby("country")
    notch_change = panel["notch"] - by_country["notch"].shift(1)
    outlook_change = panel["outlook_score"] - by_country["outlook_score"].shift(1)
    same = notch_change == 0
    panel["downgrade"] = (notch_change < 0).astype(int)
    panel["upgrade"] = (notch_change > 0).astype(int)
    panel["negative_outlook"] = (same & (outlook_change < 0)).astype(int)
    panel["positive_outlook"] = (same & (outlook_change > 0)).astype(int)
    panel["negative_action"] = panel["downgrade"] | panel["negative_outlook"]
    panel["positive_action"] = panel["upgrade"] | panel["positive_outlook"]
    panel["recent_move"] = np.sign(panel["notch"] - by_country["notch"].shift(12)).fillna(0)
    by_country = panel.groupby("country")
    for event in EVENTS:
        for h in horizons:
            # any event in m+1 .. m+h: reverse rolling max of the shifted flags
            future = by_country[event].transform(
                lambda s, h=h: s[::-1].rolling(h, min_periods=h).max()[::-1].shift(-1))
            panel[f"{event}_{h}m"] = future
    return panel


def _window_shift(values, counts, min_short, min_long):
    """(recent mean) - (reference mean) for one country's monthly series, weighted by counts."""
    total = values.fillna(0) * counts
    def window_mean(lag, length, minimum):
        s = total.shift(lag).rolling(length, min_periods=1).sum()
        n = counts.shift(lag).rolling(length, min_periods=1).sum()
        return (s / n).where(n >= minimum)
    recent = window_mean(0, SHORT, min_short)
    reference = window_mean(SHORT, LONG, min_long)
    return recent - reference


def news_shifts(gdelt_monthly):
    """news_tone_shift and news_negative_shift by country-month (months with tone count 1)."""
    news = gdelt_monthly.copy()
    news["month"] = pd.PeriodIndex(news["month"], freq="M")
    news = news[news["month"] >= NEWS_START].sort_values(["country", "month"])
    frames = []
    for country, rows in news.groupby("country"):
        months = pd.period_range(rows["month"].min(), rows["month"].max(), freq="M")
        rows = rows.set_index("month").reindex(months)
        observed = rows["gdelt_tone"].notna().astype(float)
        frames.append(pd.DataFrame({
            "country": country, "month": months,
            "news_tone_shift": _window_shift(rows["gdelt_tone"], observed,
                                             MIN_SHORT_MONTHS, MIN_LONG_MONTHS).to_numpy(),
            "news_negative_shift": _window_shift(rows["gdelt_negative_share"], observed,
                                                 MIN_SHORT_MONTHS, MIN_LONG_MONTHS).to_numpy(),
        }))
    return pd.concat(frames, ignore_index=True)


def speech_shifts(scores, index, first, last):
    """speech_tone_shift by country-month from the cleaned speech index, weighted by speeches."""
    speeches = index[["url", "country", "date"]].merge(
        scores[["url", "finbert_tone"]], on="url", how="inner").dropna(subset=["finbert_tone"])
    speeches["month"] = pd.to_datetime(speeches["date"]).dt.to_period("M")
    monthly = speeches.groupby(["country", "month"])["finbert_tone"].agg(["mean", "size"])
    months = pd.period_range(first, last, freq="M")
    frames = []
    for country, rows in monthly.groupby(level="country"):
        rows = rows.droplevel("country").reindex(months)
        counts = rows["size"].fillna(0)
        frames.append(pd.DataFrame({
            "country": country, "month": months,
            "speech_tone_shift": _window_shift(rows["mean"], counts, MIN_SHORT_SPEECHES,
                                               MIN_LONG_SPEECHES).to_numpy(),
        }))
    return pd.concat(frames, ignore_index=True)


def add_fundamentals(panel, annual, columns):
    """Fundamentals of the last complete year (y-1) for each month of year y."""
    lagged = annual[["country", "year"] + columns].copy()
    lagged["year"] = lagged["year"] + 1
    panel = panel.assign(year=panel["month"].dt.year)
    return panel.merge(lagged, on=["country", "year"], how="left")


def event_time_profile(panel, feature_frame, feature, event, window=range(-12, 4),
                       quiet=12):
    """Mean tone deviation around each event, against months with no action nearby.

    For every event month m0 and offset k, the deviation is the raw monthly
    value at m0+k minus the country's mean over m0-24 .. m0-13 (a reference
    year that ends before the window starts). The baseline repeats this for
    country-months with no rating or outlook action within `quiet` months.
    Returns one row per offset: event mean, baseline mean, difference and
    the number of events.
    """
    series = feature_frame.set_index(["country", "month"])[feature]
    any_action = panel[["country", "month", "negative_action", "positive_action"]].copy()
    any_action["action"] = any_action["negative_action"] | any_action["positive_action"]
    actions = any_action.set_index(["country", "month"])["action"]

    def deviations(country, m0):
        values = series.get(country)
        if values is None:
            return None
        ref = values.reindex(pd.period_range(m0 - 24, m0 - 13, freq="M"))
        if ref.notna().sum() < 6:
            return None
        base = ref.mean()
        out = values.reindex([m0 + k for k in window]) - base
        return out.to_numpy()

    def collect(rows):
        result = []
        for country, m0 in rows:
            d = deviations(country, m0)
            if d is not None:
                result.append((country, d))
        return result

    events = collect(panel.loc[panel[event] == 1, ["country", "month"]].itertuples(index=False))
    quiet_rows = []
    for country, flags in actions.groupby(level="country"):
        flags = flags.droplevel("country")
        near = flags[::-1].rolling(quiet + 1, min_periods=1).max()[::-1] \
            + flags.rolling(quiet + 1, min_periods=1).max()
        quiet_rows += [(country, m) for m, v in near.items() if v == 0]
    baseline = collect(quiet_rows)
    return events, baseline


def profile_table(events, baseline, window=range(-12, 4), n_boot=1000, seed=42):
    """Event minus baseline by offset, with 90% intervals resampling countries of the events."""
    rng = np.random.default_rng(seed)
    event_matrix = np.array([d for _, d in events], dtype=float)
    base_mean = np.nanmean(np.array([d for _, d in baseline], dtype=float), axis=0)
    countries = np.array([c for c, _ in events])
    unique = np.unique(countries)
    rows_of = {c: np.flatnonzero(countries == c) for c in unique}
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[c] for c in rng.choice(unique, len(unique))])
        boots.append(np.nanmean(event_matrix[idx], axis=0) - base_mean)
    boots = np.array(boots)
    diff = np.nanmean(event_matrix, axis=0) - base_mean
    return pd.DataFrame({
        "offset": list(window),
        "event_mean": np.round(np.nanmean(event_matrix, axis=0), 4),
        "baseline_mean": np.round(base_mean, 4),
        "difference": np.round(diff, 4),
        "low_90": np.round(np.nanquantile(boots, 0.05, axis=0), 4),
        "high_90": np.round(np.nanquantile(boots, 0.95, axis=0), 4),
        "events": int(len(events)),
        "countries": int(len(unique)),
    })

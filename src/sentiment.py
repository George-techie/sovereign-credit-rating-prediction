"""
sentiment.py — Yearly sentiment features for the 80-country panel.

Two sources:

    news    GDELT news tone about events in the country (all 80 countries,
            2015 onward: before 18 Feb 2015 GDELT recorded tone on another scale)
    speech  FinBERT tone of the country's central bankers' BIS speeches (the
            countries with enough speeches)

A country's average tone mostly reflects style: Malaysian central bankers and
the Filipino press sound upbeat whatever the economy does. The features are
therefore changes within a country, never raw levels:

    *_change   tone in year t minus tone in year t-1
    *_dev      tone in year t minus the country's average over all earlier
               years (needs at least MIN_PRIOR_YEARS of them)

Both use only years up to t, so no feature carries information from after t.
A speech-year needs at least MIN_SPEECHES speeches; one speech is too noisy
a reading of a year (Turkey's 2022 tone of 0.64 comes from a single speech).
"""

import pandas as pd

MIN_SPEECHES = 3
MIN_PRIOR_YEARS = 2
NEWS_FEATURES = ["news_tone_change", "news_tone_dev", "news_negative_change"]
SPEECH_FEATURES = ["speech_tone_change", "speech_tone_dev"]


def speech_tone_by_year(scores, index):
    """Country-year mean FinBERT tone over the cleaned speech index.

    `scores` is cb_finbert_speeches.csv (one row per scored speech URL);
    `index` is bis_speeches_index.csv after cleaning, which fixes the country
    and date of each speech and leaves out duplicate postings.
    """
    speeches = index[["url", "country", "date"]].merge(
        scores[["url", "finbert_tone"]], on="url", how="inner").dropna(subset=["finbert_tone"])
    speeches["year"] = pd.to_datetime(speeches["date"]).dt.year
    grouped = speeches.groupby(["country", "year"])["finbert_tone"]
    out = grouped.mean().rename("speech_tone").to_frame()
    out["speeches"] = grouped.size()
    out = out.reset_index()
    out.loc[out["speeches"] < MIN_SPEECHES, "speech_tone"] = float("nan")
    return out


def within_country_changes(frame, column, prefix):
    """{prefix}_change and {prefix}_dev of `column`, by country, from years up to t only."""
    frame = frame.sort_values(["country", "year"]).copy()
    by_country = frame.groupby("country")[column]
    previous = by_country.shift(1)
    consecutive = frame["year"] - frame.groupby("country")["year"].shift(1) == 1
    frame[f"{prefix}_change"] = (frame[column] - previous).where(consecutive)
    prior_mean = by_country.transform(lambda s: s.shift(1).expanding().mean())
    prior_count = by_country.transform(lambda s: s.shift(1).expanding().count())
    frame[f"{prefix}_dev"] = (frame[column] - prior_mean).where(prior_count >= MIN_PRIOR_YEARS)
    return frame


def news_features(gdelt_annual):
    news = gdelt_annual[["country", "year", "gdelt_tone", "gdelt_negative_share"]].dropna(
        subset=["gdelt_tone"])
    news = within_country_changes(news, "gdelt_tone", "news_tone")
    news = within_country_changes(news, "gdelt_negative_share", "news_negative")
    return news[["country", "year"] + NEWS_FEATURES]


def speech_features(speech_annual):
    speech = within_country_changes(speech_annual.dropna(subset=["speech_tone"]),
                                    "speech_tone", "speech_tone")
    return speech[["country", "year"] + SPEECH_FEATURES]


def add_sentiment(panel, gdelt_annual, speech_annual):
    """The annual panel with the news and speech features joined on country-year."""
    return (panel.merge(news_features(gdelt_annual), on=["country", "year"], how="left")
                 .merge(speech_features(speech_annual), on=["country", "year"], how="left"))

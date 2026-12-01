"""Speech cleaning and sentiment features: duplicates, dates, and no information from the future."""

import numpy as np
import pandas as pd

from src.sentiment import MIN_SPEECHES, speech_tone_by_year, within_country_changes
from src.speeches import correct_dates, drop_duplicates


def speeches(**columns):
    base = {"url": ["https://www.bis.org/review/r230320b.htm"],
            "date": [pd.Timestamp("2023-03-14")], "speaker": ["A"], "title": ["T"],
            "words": [1000], "full_text": ["x " * 2000]}
    base.update(columns)
    return pd.DataFrame(base)


def test_date_after_publication_is_replaced():
    fixed = correct_dates(speeches(date=[pd.Timestamp("2024-12-08")]))
    assert fixed["date"].iloc[0] == pd.Timestamp("2023-03-20")
    assert fixed["date_corrected"].iloc[0]


def test_year_typo_is_replaced_but_late_posting_is_kept():
    typo = correct_dates(speeches(date=[pd.Timestamp("2013-02-13")]))
    late = correct_dates(speeches(date=[pd.Timestamp("2021-06-01")]))
    assert typo["date"].iloc[0].year == 2023
    assert late["date"].iloc[0] == pd.Timestamp("2021-06-01")


def test_seven_digit_url_is_left_alone():
    fixed = correct_dates(speeches(url=["https://www.bis.org/review/r1607013a.htm"],
                                   date=[pd.Timestamp("2016-07-11")]))
    assert fixed["date"].iloc[0] == pd.Timestamp("2016-07-11")


def test_duplicates_dropped_but_same_day_different_speeches_kept():
    day = pd.Timestamp("2021-03-23")
    frame = pd.DataFrame({
        "url": ["u1", "u2", "u3", "u4"], "date": [day] * 4, "speaker": ["A"] * 4,
        "title": ["Release", "Press conference", "Climate", "Outlook"],
        "words": [1165, 1162, 2988, 2968],
        "full_text": ["a " * 1165, "b " * 1162, "c " * 2988, "d " * 2968],
    })
    kept = drop_duplicates(frame)
    assert sorted(kept["url"]) == ["u1", "u3", "u4"]


def test_thin_speech_years_are_blanked():
    index = pd.DataFrame({"url": list("abcd"), "country": ["X"] * 4,
                          "date": ["2020-01-01"] * (MIN_SPEECHES) + ["2021-01-01"]})
    scores = pd.DataFrame({"url": list("abcd"), "finbert_tone": [0.1, 0.2, 0.3, 0.9]})
    annual = speech_tone_by_year(scores, index).set_index("year")
    assert np.isclose(annual.loc[2020, "speech_tone"], 0.2)
    assert np.isnan(annual.loc[2021, "speech_tone"])


def test_changes_use_only_past_years():
    frame = pd.DataFrame({"country": ["X"] * 4, "year": [2016, 2017, 2018, 2020],
                          "tone": [1.0, 2.0, 4.0, 10.0]})
    out = within_country_changes(frame, "tone", "t").set_index("year")
    assert out.loc[2017, "t_change"] == 1.0
    assert np.isnan(out.loc[2020, "t_change"])  # 2019 missing: no one-year change
    assert np.isnan(out.loc[2017, "t_dev"])  # only one earlier year
    assert out.loc[2018, "t_dev"] == 4.0 - 1.5
    assert out.loc[2020, "t_dev"] == 10.0 - 7.0 / 3

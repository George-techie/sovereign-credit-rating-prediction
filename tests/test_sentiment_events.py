"""Monthly rating states, event flags, forward outcomes and tone shifts (src/sentiment_events.py)."""

import numpy as np
import pandas as pd

from src.sentiment_events import add_events, monthly_ratings, news_shifts


def history():
    return pd.DataFrame({
        "country": ["A", "A", "A", "A"],
        "date": ["2014-06-10", "2016-03-05", "2016-07-20", "2016-07-28"],
        "rating": ["BB", "BB", "BB-", "BB-"],
        "outlook": ["Stable", "Negative", "Negative", "Stable"],
    })


def test_month_end_state_carries_forward_and_takes_the_last_action():
    state = monthly_ratings(history(), "2016-01", "2016-08").set_index("month")
    assert state.loc[pd.Period("2016-01", "M"), "outlook_score"] == 0
    assert state.loc[pd.Period("2016-03", "M"), "outlook_score"] == -1
    # two actions in July: the later one (outlook back to stable) sets the state
    july = state.loc[pd.Period("2016-07", "M")]
    assert july["notch"] == 9 and july["outlook_score"] == 0


def test_events_and_forward_outcomes():
    panel = add_events(monthly_ratings(history(), "2016-01", "2016-12"), horizons=(3,))
    panel = panel.set_index("month")
    assert panel.loc[pd.Period("2016-03", "M"), "negative_outlook"] == 1
    assert panel.loc[pd.Period("2016-07", "M"), "downgrade"] == 1
    # a downgrade in July is in the 3-month window of April, May and June, not March
    assert panel.loc[pd.Period("2016-04", "M"), "downgrade_3m"] == 1
    assert panel.loc[pd.Period("2016-06", "M"), "downgrade_3m"] == 1
    assert panel.loc[pd.Period("2016-07", "M"), "downgrade_3m"] == 0
    # windows running past the data are unknown, not zero
    assert np.isnan(panel.loc[pd.Period("2016-12", "M"), "downgrade_3m"])


def test_tone_shift_uses_only_past_months():
    months = pd.period_range("2015-03", "2017-12", freq="M").astype(str)
    tone = np.r_[np.zeros(20), np.ones(len(months) - 20)]
    gdelt = pd.DataFrame({"country": "A", "month": months, "gdelt_tone": tone,
                          "gdelt_negative_share": 0.5})
    shifts = news_shifts(gdelt).set_index("month")["news_tone_shift"]
    first_jump = pd.Period(months[20], "M")
    assert shifts.loc[first_jump - 1] == 0           # nothing known before the jump
    assert shifts.loc[first_jump] > 0                # the jump shows in its own month
    changed = gdelt.copy()
    changed.loc[30:, "gdelt_tone"] = 100.0            # change only later months
    later = news_shifts(changed).set_index("month")["news_tone_shift"]
    assert later.loc[:pd.Period(months[29], "M")].equals(shifts.loc[:pd.Period(months[29], "M")])

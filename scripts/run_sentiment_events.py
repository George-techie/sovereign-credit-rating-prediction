"""
run_sentiment_events.py
-----------------------
Monthly sentiment around dated S&P rating and outlook actions (Phase 1
extension of the yearly sentiment test). Three questions:

1. Event time: does news or speech tone move in the months before an action,
   compared with months with no action nearby?
2. Prediction: does a tone shift predict an action in the next 3 or 6 months,
   beyond the current rating, outlook, recent move and fundamentals? Outlook
   changes count as events, so there are about twice as many as in the
   yearly test.
3. Without the rating: does tone help when the model is not given the
   rating and outlook (fundamentals only), where it could stand in for them?

Design (see src/sentiment_events.py): country-months from 2016 to 2025; tone
features from months up to m; outcomes over m+1 .. m+h; fundamentals from the
last complete year. Association: logit with country-clustered standard
errors. Out of sample: for each test year 2020-2025, an L2 logistic regression
trained on months whose outcome window closed before that year, with and
without tone; pooled AUC with a 90% interval from resampling countries.

Writes results/sentiment_events/. Run from the repository root:
    python scripts/run_sentiment_events.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.annual_panel import build_annual_panel  # noqa: E402
from src.sentiment_events import (  # noqa: E402
    EVENTS, NEWS_START, add_events, add_fundamentals, event_time_profile, monthly_ratings,
    news_shifts, profile_table, speech_shifts,
)

RAW = Path("data/raw")
OUT = Path("results/sentiment_events")
FIRST, LAST = "2016-01", "2025-12"          # modelling months
FUNDAMENTALS = ["gdp_growth", "inflation_slog", "debt_to_gdp", "debt_change_1y",
                "fiscal_balance", "current_account_pct_gdp"]
RATING_STATE = ["notch", "outlook_score", "recent_move"]
CONTROL_SETS = {"full": RATING_STATE + FUNDAMENTALS, "fundamentals only": FUNDAMENTALS}
NEWS = ["news_tone_shift", "news_negative_shift"]
SPEECH = ["speech_tone_shift"]
HORIZONS = (3, 6)
TEST_YEARS = range(2020, 2026)
PRIMARY = [("negative_action", 6), ("positive_action", 6)]
BOOTSTRAP = 1000
SEED = 42


def load():
    history = pd.read_csv(RAW / "credit_ratings/sp_rating_history.csv")
    ratings = add_events(monthly_ratings(history, "2015-01", "2026-06"), HORIZONS)
    texts = RAW / "central_bank_texts"
    scores = pd.read_csv(texts / "cb_finbert_speeches.csv")
    index = pd.read_csv(texts / "bis_speeches_index.csv")
    gdelt = pd.read_csv(RAW / "gdelt/gdelt_tone_monthly.csv")
    panel = (ratings
             .merge(news_shifts(gdelt), on=["country", "month"], how="left")
             .merge(speech_shifts(scores, index, "2014-01", "2025-12"),
                    on=["country", "month"], how="left"))
    annual = build_annual_panel(
        pd.read_csv(RAW / "macro/worldbank_macro.csv"),
        pd.read_csv(RAW / "macro/imf_weo_fiscal.csv"),
        pd.read_csv(RAW / "credit_ratings/sp_ratings_annual.csv"),
    )
    panel = add_fundamentals(panel, annual, FUNDAMENTALS)
    rows = panel[(panel["month"] >= pd.Period(FIRST, "M"))
                 & (panel["month"] <= pd.Period(LAST, "M"))].copy()
    controls = RATING_STATE + FUNDAMENTALS
    rows[controls] = rows[controls].fillna(rows[controls].median())
    return panel, rows, gdelt, scores, index


def association(rows, outcome, feature):
    data = rows.dropna(subset=[feature, outcome])
    X = data[CONTROL_SETS["full"] + [feature]].copy()
    X[feature] = (X[feature] - X[feature].mean()) / X[feature].std()
    X = sm.add_constant(X)
    try:
        fit = sm.Logit(data[outcome], X).fit(
            disp=False, maxiter=300, cov_type="cluster",
            cov_kwds={"groups": pd.factorize(data["country"])[0]})
        coef, p = fit.params[feature], fit.pvalues[feature]
    except (np.linalg.LinAlgError, ValueError):
        coef, p = np.nan, np.nan
    return {"outcome": outcome, "feature": feature, "rows": len(data),
            "countries": data["country"].nunique(),
            "event_months": int(data[outcome.rsplit("_", 1)[0]].sum()),
            "odds_ratio_per_sd": round(float(np.exp(coef)), 3), "p_value_clustered": round(p, 4)}


def out_of_sample(rows, outcome, h, features, control_set):
    data = rows.dropna(subset=[outcome]).dropna(subset=features, how="all").copy()
    data[features] = data[features].fillna(0.0)
    controls = CONTROL_SETS[control_set]
    preds = []
    for year in TEST_YEARS:
        # train only on months whose outcome window closed before the test year
        cutoff = pd.Period(f"{year - 1}-12", "M") - h
        train = data[data["month"] <= cutoff]
        test = data[data["month"].dt.year == year]
        if test.empty or train[outcome].nunique() < 2:
            continue
        out = test[["country", outcome]].copy()
        for name, columns in (("base", controls), ("tone", controls + features)):
            scaler = StandardScaler().fit(train[columns])
            model = LogisticRegression(C=1.0, max_iter=3000).fit(
                scaler.transform(train[columns]), train[outcome])
            out[name] = model.predict_proba(scaler.transform(test[columns]))[:, 1]
        preds.append(out)
    pooled = pd.concat(preds)
    y = pooled[outcome]
    row = {"outcome": outcome, "controls": control_set, "features": "+".join(features),
           "test_rows": len(pooled), "test_countries": pooled["country"].nunique(),
           "positive_rows": int(y.sum())}
    for name in ("base", "tone"):
        row[f"auc_{name}"] = round(roc_auc_score(y, pooled[name]), 4)
        row[f"logloss_{name}"] = round(log_loss(y, pooled[name], labels=[0, 1]), 4)
    row["auc_gain"] = round(row["auc_tone"] - row["auc_base"], 4)
    low, high = auc_gain_interval(pooled, outcome)
    row["auc_gain_low_90"], row["auc_gain_high_90"] = low, high
    return row


def auc_gain_interval(pooled, outcome):
    rng = np.random.default_rng(SEED)
    groups = {c: g for c, g in pooled.groupby("country")}
    names = list(groups)
    gains = []
    for _ in range(BOOTSTRAP):
        sample = pd.concat([groups[c] for c in rng.choice(names, len(names))])
        if sample[outcome].nunique() < 2:
            continue
        gains.append(roc_auc_score(sample[outcome], sample["tone"])
                     - roc_auc_score(sample[outcome], sample["base"]))
    return round(float(np.quantile(gains, 0.05)), 4), round(float(np.quantile(gains, 0.95)), 4)


def event_study(panel, gdelt, scores, index):
    news = gdelt.copy()
    news["month"] = pd.PeriodIndex(news["month"], freq="M")
    news = news[news["month"] >= NEWS_START][["country", "month", "gdelt_tone"]]
    speeches = index[["url", "country", "date"]].merge(scores[["url", "finbert_tone"]], on="url")
    speeches["month"] = pd.to_datetime(speeches["date"]).dt.to_period("M")
    speech = (speeches.groupby(["country", "month"])["finbert_tone"].mean()
              .rename("speech_tone").reset_index())
    # events late enough for a full reference year after the tone series start
    eligible = panel[(panel["month"] >= NEWS_START + 24) & (panel["month"] <= pd.Period(LAST, "M"))]
    tables = []
    for source, frame, column in (("news", news, "gdelt_tone"), ("speech", speech, "speech_tone")):
        for event in EVENTS:
            events, baseline = event_time_profile(eligible, frame, column, event)
            if len(events) < 5:
                continue
            tables.append(profile_table(events, baseline, n_boot=BOOTSTRAP, seed=SEED)
                          .assign(source=source, event=event))
    return pd.concat(tables, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel, rows, gdelt, scores, index = load()

    assoc = [association(rows, f"{event}_{h}m", feature)
             for event in EVENTS for h in HORIZONS for feature in NEWS + SPEECH]
    assoc = pd.DataFrame(assoc)
    assoc["primary"] = [(o.rsplit("_", 1)[0], int(o.rsplit("_", 1)[1][:-1])) in PRIMARY
                        and f == "news_tone_shift" for o, f in zip(assoc["outcome"], assoc["feature"])]

    oos = []
    for event in ("negative_action", "positive_action", "downgrade", "negative_outlook"):
        for control_set in CONTROL_SETS:
            for features in (NEWS, SPEECH):
                oos.append(out_of_sample(rows, f"{event}_6m", 6, features, control_set))
    oos = pd.DataFrame(oos)

    profile = event_study(panel, gdelt, scores, index)

    assoc.to_csv(OUT / "association.csv", index=False)
    oos.to_csv(OUT / "out_of_sample.csv", index=False)
    profile.to_csv(OUT / "event_time.csv", index=False)
    events = {e: int(rows[e].sum()) for e in EVENTS}
    summary = {
        "months": [FIRST, LAST], "country_months": len(rows), "countries": rows["country"].nunique(),
        "event_months": events,
        "news_rows": int(rows["news_tone_shift"].notna().sum()),
        "speech_rows": int(rows["speech_tone_shift"].notna().sum()),
        "speech_countries": int(rows.loc[rows["speech_tone_shift"].notna(), "country"].nunique()),
        "primary_tests": [f"{e}_{h}m ~ news_tone_shift" for e, h in PRIMARY],
        "tests_run": {"association": len(assoc), "out_of_sample": len(oos)},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 220)
    print(json.dumps(summary, indent=2))
    print("\nAssociation\n", assoc.to_string(index=False))
    print("\nOut of sample\n", oos.to_string(index=False))
    window = profile[profile["offset"].isin([-6, -3, -1, 0])]
    print("\nEvent time (selected offsets)\n", window.to_string(index=False))


if __name__ == "__main__":
    main()

"""
run_sentiment_test.py
---------------------
Does sentiment help predict next year's S&P rating move, beyond fundamentals
and the current rating? Tested for two sources (see src/sentiment.py):

    news    GDELT news tone, all countries, feature years 2016-2024
    speech  FinBERT tone of central bankers' speeches, countries with at least
            MIN_SPEECH_YEARS years of 3+ speeches, feature years 2012-2024

The outcomes are a downgrade, and an upgrade, from end of year t to end of
year t+1. Rating moves are rare and sentiment covers fewer rows than
Experiment A, so two simple tests are used rather than the full model set:

1. Association: logit of the outcome on the controls plus one sentiment
   feature, standard errors clustered by country. Coefficients are per one
   standard deviation of the feature.
2. Out of sample: for each target year 2020-2025, an L2 logistic regression
   is trained on all earlier target years and predicts that year, with and
   without the sentiment features, on the same rows. Pooled AUC and log loss
   are compared, with a 90% interval for the AUC gain from resampling
   countries.

The controls include the rating move during year t, because news reports a
downgrade in the year it happens and downgrades come in runs; without it,
sentiment could look predictive merely by echoing the last move.

Writes results/sentiment/. Run from the repository root:
    python scripts/run_sentiment_test.py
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
from src.annual_panel import build_annual_panel, modelling_rows  # noqa: E402
from src.sentiment import (  # noqa: E402
    NEWS_FEATURES, SPEECH_FEATURES, add_sentiment, speech_tone_by_year,
)

RAW = Path("data/raw")
OUT = Path("results/sentiment")
CONTROLS = ["notch", "outlook_score", "last_move", "gdp_growth", "inflation_slog",
            "debt_to_gdp", "debt_change_1y", "fiscal_balance", "current_account_pct_gdp"]
TEST_YEARS = range(2020, 2026)
MIN_SPEECH_YEARS = 8
BOOTSTRAP = 2000
SEED = 42
OUTCOMES = {"downgrade": -1, "upgrade": 1}


def load_rows():
    panel = build_annual_panel(
        pd.read_csv(RAW / "macro/worldbank_macro.csv"),
        pd.read_csv(RAW / "macro/imf_weo_fiscal.csv"),
        pd.read_csv(RAW / "credit_ratings/sp_ratings_annual.csv"),
    )
    panel["last_move"] = np.sign(panel.groupby("country")["notch"].diff()).fillna(0)
    texts = RAW / "central_bank_texts"
    speech_annual = speech_tone_by_year(pd.read_csv(texts / "cb_finbert_speeches.csv"),
                                        pd.read_csv(texts / "bis_speeches_index.csv"))
    panel = add_sentiment(panel, pd.read_csv(RAW / "gdelt/gdelt_tone_annual.csv"), speech_annual)
    rows = modelling_rows(panel)
    for outcome, sign in OUTCOMES.items():
        rows[outcome] = (rows["next_direction"] == sign).astype(int)
    rows[CONTROLS] = rows[CONTROLS].fillna(rows[CONTROLS].median())
    deep = speech_annual[speech_annual["speech_tone"].notna()].groupby("country").size()
    return rows, speech_annual, sorted(deep[deep >= MIN_SPEECH_YEARS].index)


def association(rows, features, outcome):
    """One logit per sentiment feature: coefficient per SD, clustered p-value."""
    results = []
    for feature in features:
        data = rows.dropna(subset=[feature])
        X = data[CONTROLS + [feature]].copy()
        X[feature] = (X[feature] - X[feature].mean()) / X[feature].std()
        X = sm.add_constant(X)
        try:
            fit = sm.Logit(data[outcome], X).fit(
                disp=False, maxiter=200, cov_type="cluster",
                cov_kwds={"groups": pd.factorize(data["country"])[0]})
            coef, p = fit.params[feature], fit.pvalues[feature]
        except np.linalg.LinAlgError:
            coef, p = np.nan, np.nan
        results.append({"outcome": outcome, "feature": feature, "rows": len(data),
                        "countries": data["country"].nunique(), "events": int(data[outcome].sum()),
                        "coef_per_sd": round(coef, 3), "odds_ratio_per_sd": round(np.exp(coef), 3),
                        "p_value_clustered": round(p, 4)})
    return results


def out_of_sample(rows, features, outcome):
    """Expanding-window predictions for the test years, with and without the features."""
    data = rows.dropna(subset=features, how="all").copy()
    data[features] = data[features].fillna(0.0)  # a missing change: no news, no move
    predictions = []
    for year in TEST_YEARS:
        train, test = data[data["target_year"] < year], data[data["target_year"] == year]
        if test.empty or train[outcome].nunique() < 2:
            continue
        out = test[["country", "target_year", outcome]].copy()
        for name, columns in {"base": CONTROLS, "sentiment": CONTROLS + features}.items():
            scaler = StandardScaler().fit(train[columns])
            model = LogisticRegression(C=1.0, max_iter=2000).fit(
                scaler.transform(train[columns]), train[outcome])
            out[name] = model.predict_proba(scaler.transform(test[columns]))[:, 1]
        predictions.append(out)
    pooled = pd.concat(predictions)
    y = pooled[outcome]
    summary = {"outcome": outcome, "test_rows": len(pooled),
               "test_countries": pooled["country"].nunique(), "test_events": int(y.sum())}
    if y.nunique() < 2:
        return summary, pooled
    for name in ("base", "sentiment"):
        summary[f"auc_{name}"] = round(roc_auc_score(y, pooled[name]), 4)
        summary[f"logloss_{name}"] = round(log_loss(y, pooled[name], labels=[0, 1]), 4)
    summary["auc_gain"] = round(summary["auc_sentiment"] - summary["auc_base"], 4)
    summary["auc_gain_90pct"] = auc_gain_interval(pooled, outcome)
    return summary, pooled


def auc_gain_interval(pooled, outcome):
    """90% interval of the AUC gain, resampling whole countries."""
    rng = np.random.default_rng(SEED)
    groups = {c: g for c, g in pooled.groupby("country")}
    names = list(groups)
    gains = []
    for _ in range(BOOTSTRAP):
        sample = pd.concat([groups[c] for c in rng.choice(names, len(names))])
        if sample[outcome].nunique() < 2:
            continue
        gains.append(roc_auc_score(sample[outcome], sample["sentiment"])
                     - roc_auc_score(sample[outcome], sample["base"]))
    return [round(float(q), 4) for q in np.percentile(gains, [5, 95])]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, speech_annual, speech_countries = load_rows()
    tests = {
        "news": (rows, NEWS_FEATURES),
        "speech": (rows[rows["country"].isin(speech_countries)], SPEECH_FEATURES),
    }
    assoc, oos, all_predictions = [], [], []
    for source, (data, features) in tests.items():
        for outcome in OUTCOMES:
            assoc += [{"source": source, **r} for r in association(data, features, outcome)]
            summary, predictions = out_of_sample(data, features, outcome)
            oos.append({"source": source, **summary})
            all_predictions.append(predictions.assign(source=source, outcome=outcome)
                                   .rename(columns={outcome: "actual"}))

    assoc, oos = pd.DataFrame(assoc), pd.DataFrame(oos)
    assoc.to_csv(OUT / "association.csv", index=False)
    oos.to_csv(OUT / "out_of_sample.csv", index=False)
    pd.concat(all_predictions).to_csv(OUT / "test_predictions.csv", index=False)
    speech_annual.to_csv(OUT / "speech_tone_annual.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({
        "controls": CONTROLS,
        "speech_countries": speech_countries,
        "test_target_years": [min(TEST_YEARS), max(TEST_YEARS)],
    }, indent=2))

    pd.set_option("display.width", 220)
    print(f"Speech countries ({len(speech_countries)}): {', '.join(speech_countries)}\n")
    print("Association (logit, clustered by country)\n", assoc.to_string(index=False))
    print("\nOut of sample, target years 2020-2025\n", oos.to_string(index=False))


if __name__ == "__main__":
    main()

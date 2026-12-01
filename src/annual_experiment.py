"""
annual_experiment.py — Experiment A: next-year S&P rating for 80 countries.

Split by the year being predicted (t+1), so every model is tested on years it
never saw: train 2012-2017, validation 2018-2019, test 2020-2025. The test
years include COVID, the 2022 rate shock and several defaults.

The panel starts with ratings at the end of 2011: before that the S&P source
lists only some countries (5 in 2000, 48 in 2010, against 68-71 from 2011), so
earlier years would over-represent whichever countries happen to have them.

Ratings rarely change from one year to the next, so "same as now" is already
very accurate. Every model is therefore compared with that persistence
baseline, and the downgrade / no change / upgrade task measures what persistence
cannot do.

Feature sets:
    fundamentals         economics only: what the macro and fiscal data imply
    fundamentals+rating  plus the current notch and outlook
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.miscmodels.ordinal_model import OrderedModel
from torch.utils.data import DataLoader, TensorDataset

from .annual_panel import FUNDAMENTALS, RATING_STATE
from .metrics import compute_classification_metrics
from .train import SovereignLSTM, get_class_weights, train_xgboost

FIRST_TARGET_YEAR = 2012
TRAIN_LAST_TARGET_YEAR = 2017
VAL_LAST_TARGET_YEAR = 2019
FEATURE_SETS = {
    "fundamentals": FUNDAMENTALS,
    "fundamentals+rating": FUNDAMENTALS + RATING_STATE,
}
SEQ_LEN = 5  # years of history the LSTM sees
SEED = 42
DIRECTIONS = [-1, 0, 1]


def split_by_target_year(rows):
    rows = rows[rows["target_year"] >= FIRST_TARGET_YEAR]
    train = rows[rows["target_year"] <= TRAIN_LAST_TARGET_YEAR]
    val = rows[(rows["target_year"] > TRAIN_LAST_TARGET_YEAR)
               & (rows["target_year"] <= VAL_LAST_TARGET_YEAR)]
    test = rows[rows["target_year"] > VAL_LAST_TARGET_YEAR]
    return train.copy(), val.copy(), test.copy()


def prepare_matrices(train, val, test, features):
    """Impute with training medians, then standardize with the training scaler."""
    medians = train[features].median()
    scaler = StandardScaler().fit(train[features].fillna(medians))

    def transform(frame):
        return scaler.transform(frame[features].fillna(medians))

    return transform(train), transform(val), transform(test), medians, scaler


# ----------------------------------------------------------------- class models

def persistence(test):
    return test["rating_class"].to_numpy()


def fit_ordered_logit(X_train, y_train, X_test):
    """Proportional-odds logit: the classic model for ordered rating classes."""
    model = OrderedModel(y_train, X_train, distr="logit").fit(method="bfgs", disp=False,
                                                              maxiter=500)
    # Columns follow the classes seen in training: with no default in y_train
    # there are two, which must map back to 1 and 2, not 0 and 1.
    seen = np.unique(np.asarray(y_train, dtype=int))
    proba_seen = np.asarray(model.predict(X_test))
    proba = np.zeros((len(proba_seen), 3))
    proba[:, seen] = proba_seen
    return seen[proba_seen.argmax(axis=1)], proba


def fit_xgboost_class(X_train, y_train, X_val, y_val, X_test):
    """The project's tuned XGBoost (grid on validation, refit on train+val).

    XGBoost needs the training labels to be 0..k-1. When a class is missing
    from training (no default before 2020 in the monthly data), the classes
    seen are renumbered, validation rows of unseen classes are left out of
    tuning, and predictions are mapped back to the original labels.
    """
    y_train, y_val = np.asarray(y_train, dtype=int), np.asarray(y_val, dtype=int)
    seen = np.unique(y_train)
    if len(seen) == 3:
        model = train_xgboost(X_train, y_train, X_val, y_val, get_class_weights(y_train))
        return model.predict(X_test).astype(int), model
    index = {label: i for i, label in enumerate(seen)}
    known = np.isin(y_val, seen)
    model = _tuned_xgboost_binary(
        X_train, np.vectorize(index.get)(y_train),
        X_val[known], np.vectorize(index.get)(y_val[known]),
    )
    return seen[model.predict(X_test).astype(int)], model


def _tuned_xgboost_binary(X_train, y_train, X_val, y_val):
    """The same grid as train_xgboost, for two classes, refit on train+val."""
    weights = compute_sample_weight("balanced", y_train)
    best_acc, best_params = -1.0, None
    for n_estimators in (200, 400):
        for max_depth in (3, 5):
            for learning_rate in (0.05, 0.1):
                params = dict(n_estimators=n_estimators, max_depth=max_depth,
                              learning_rate=learning_rate, subsample=0.8,
                              colsample_bytree=0.8, random_state=SEED, verbosity=0)
                model = xgb.XGBClassifier(**params).fit(X_train, y_train, sample_weight=weights)
                acc = accuracy_score(y_val, model.predict(X_val)) if len(y_val) else 0.0
                if acc > best_acc:
                    best_acc, best_params = acc, params
    X_all, y_all = np.vstack([X_train, X_val]), np.concatenate([y_train, y_val])
    return xgb.XGBClassifier(**best_params).fit(
        X_all, y_all, sample_weight=compute_sample_weight("balanced", y_all))


def country_sequences(panel, rows, features, medians, scaler, seq_len=SEQ_LEN):
    """For each row, the country's last `seq_len` years of features up to year t.

    Years before the country's first observation repeat the first year, so
    every sequence has the same length without borrowing other countries' data.
    """
    filled = panel.copy()
    filled[features] = filled[features].fillna(medians)
    scaled = pd.DataFrame(scaler.transform(filled[features]), index=filled.index)
    sequences = []
    for _, row in rows.iterrows():
        history = filled[(filled["country"] == row["country"]) & (filled["year"] <= row["year"])]
        window = scaled.loc[history.index[-seq_len:]].to_numpy()
        if len(window) < seq_len:
            window = np.vstack([np.repeat(window[:1], seq_len - len(window), axis=0), window])
        sequences.append(window)
    return np.asarray(sequences, dtype=np.float32)


def fit_lstm(seq_train, y_train, seq_val, y_val, seq_test, epochs=60, lr=1e-3):
    """The project's SovereignLSTM on yearly sequences; best epoch by validation accuracy."""
    torch.manual_seed(SEED)
    model = SovereignLSTM(input_size=seq_train.shape[2])
    weights = get_class_weights(y_train)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([weights[c] for c in range(3)],
                                                        dtype=torch.float))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    labels = torch.tensor(np.asarray(y_train), dtype=torch.long)  # int32 on Windows otherwise
    loader = DataLoader(TensorDataset(torch.tensor(seq_train), labels),
                        batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    best_acc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            criterion(model(X_batch), y_batch).backward()
            optimizer.step()
        val_acc = accuracy_score(y_val, _lstm_predict(model, seq_val))
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return _lstm_predict(model, seq_test)


def _lstm_predict(model, sequences):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(sequences)).argmax(dim=1).numpy()


# ------------------------------------------------------------- direction task

def fit_direction_xgboost(X_train, d_train, X_val, d_val, X_test):
    """Downgrade / no change / upgrade, classes shifted to 0 / 1 / 2 for XGBoost."""
    shift = 1
    model = train_xgboost(X_train, d_train + shift, X_val, d_val + shift,
                          get_class_weights(d_train + shift))
    return model.predict(X_test).astype(int) - shift


def outlook_rule(test):
    """The obvious challenger: move in the direction of a non-stable outlook.

    A negative outlook (or watch) predicts a downgrade, a positive one an
    upgrade, a stable or developing one no change.
    """
    return np.sign(test["outlook_score"].to_numpy()).astype(int)


def _direction_counts(true_direction, predicted_direction, direction):
    flagged = predicted_direction == direction
    actual = true_direction == direction
    hits = int((flagged & actual).sum())
    return hits, int(flagged.sum()), int(actual.sum())


def direction_metrics(true_direction, predicted_direction, model_name):
    """Recall, precision and false alarms for downgrades and upgrades.

    Recall alone flatters a model that flags many moves: precision and the
    count of false alarms show what each caught move costs.
    """
    true_direction = np.asarray(true_direction)
    predicted_direction = np.asarray(predicted_direction)
    row = {
        "Model": model_name,
        "Accuracy": round(accuracy_score(true_direction, predicted_direction), 4),
        "Macro F1": round(f1_score(true_direction, predicted_direction, labels=DIRECTIONS,
                                   average="macro", zero_division=0), 4),
    }
    for name, direction in (("Downgrade", -1), ("Upgrade", 1)):
        hits, flagged, actual = _direction_counts(true_direction, predicted_direction, direction)
        row[f"{name} recall"] = round(hits / actual, 4) if actual else None
        row[f"{name} precision"] = round(hits / flagged, 4) if flagged else None
        row[f"{name}s flagged"] = flagged
        row[f"{name} false alarms"] = flagged - hits
    row["Downgrades"] = int((true_direction == -1).sum())
    row["Upgrades"] = int((true_direction == 1).sum())
    return row


def direction_intervals(test, predictions, n_boot=2000, level=0.90, seed=SEED):
    """Country-bootstrap intervals for downgrade and upgrade recall and precision.

    Whole countries are resampled with replacement, because a country's rating
    moves are correlated across years. With about 46 downgrades and 31
    upgrades the intervals are wide, and they should be reported as such.
    """
    rng = np.random.default_rng(seed)
    countries = test["country"].to_numpy()
    unique = np.unique(countries)
    rows_of = {c: np.flatnonzero(countries == c) for c in unique}
    true_direction = test["next_direction"].to_numpy()
    tail = (1 - level) / 2
    out = []
    for name, predicted in predictions.items():
        predicted = np.asarray(predicted)
        draws = {key: [] for key in ("Downgrade recall", "Downgrade precision",
                                     "Upgrade recall", "Upgrade precision")}
        for _ in range(n_boot):
            idx = np.concatenate([rows_of[c] for c in rng.choice(unique, len(unique))])
            for label, direction in (("Downgrade", -1), ("Upgrade", 1)):
                hits, flagged, actual = _direction_counts(true_direction[idx], predicted[idx],
                                                          direction)
                if actual:
                    draws[f"{label} recall"].append(hits / actual)
                if flagged:
                    draws[f"{label} precision"].append(hits / flagged)
        row = {"Model": name}
        for key, values in draws.items():
            row[f"{key} low"] = round(float(np.quantile(values, tail)), 4) if values else None
            row[f"{key} high"] = round(float(np.quantile(values, 1 - tail)), 4) if values else None
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------ regional analysis

def class_metrics_on_changes(test, predictions):
    """Accuracy on the test rows whose class actually changed: where persistence scores 0."""
    changed = (test["next_class"] != test["rating_class"]).to_numpy()
    rows = []
    for name, predicted in predictions.items():
        predicted = np.asarray(predicted)
        rows.append({
            "Model": name,
            "Changed rows": int(changed.sum()),
            "Accuracy on changes": (round(accuracy_score(test["next_class"][changed],
                                                         predicted[changed]), 4)
                                    if changed.any() else None),
        })
    return pd.DataFrame(rows)


def notch_residuals_by_region(train, test, medians):
    """Is a region rated below what its fundamentals imply?

    A gradient-boosted regression of next year's notch on fundamentals only is
    fit on the training years; the test residual (actual minus predicted notch)
    averaged by region says whether S&P rates that region above (+) or below
    (-) its fundamentals. Standard errors are clustered by country, because a
    country's years are not independent.
    """
    model = xgb.XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=SEED)
    model.fit(train[FUNDAMENTALS].fillna(medians), train["next_notch"])
    scored = test.assign(
        predicted_notch=model.predict(test[FUNDAMENTALS].fillna(medians)),
    )
    scored["residual"] = scored["next_notch"] - scored["predicted_notch"]
    rows = []
    for region, group in scored.groupby("region"):
        per_country = group.groupby("country")["residual"].mean()
        rows.append({
            "Region": region,
            "Countries": int(per_country.size),
            "Country-years": int(len(group)),
            "Mean residual (notches)": round(group["residual"].mean(), 3),
            "Clustered s.e.": (round(per_country.std(ddof=1) / np.sqrt(per_country.size), 3)
                               if per_country.size > 1 else None),
        })
    return pd.DataFrame(rows).sort_values("Mean residual (notches)"), scored


def metrics_table(test, predictions):
    return pd.DataFrame([
        compute_classification_metrics(test["next_class"], predicted, model_name=name)
        for name, predicted in predictions.items()
    ])


def regional_accuracy(test, predictions):
    rows = []
    for region, group in test.groupby("region"):
        row = {"Region": region, "Rows": len(group)}
        for name, predicted in predictions.items():
            predicted = pd.Series(np.asarray(predicted), index=test.index).loc[group.index]
            row[name] = round(accuracy_score(group["next_class"], predicted), 4)
        rows.append(row)
    return pd.DataFrame(rows)

"""
score_finbert.py
----------------
Scores the central-bank speeches selected by prepare_bis_speeches.py with
FinBERT (ProsusAI/finbert), sentence by sentence, and writes:

    data/raw/central_bank_texts/cb_finbert_speeches.csv   one row per speech
    data/raw/central_bank_texts/cb_finbert_annual.csv     country-year averages
    data/raw/central_bank_texts/cb_finbert_monthly.csv    country-month averages

FinBERT reads at most 512 tokens, and speeches run to thousands of words, so
each speech is split into sentences and every sentence is scored. A speech's
tone is the mean over its sentences of P(positive) - P(negative); the shares
of sentences classed positive and negative are kept too. Country-year and
country-month values average the speeches in that period.

Scoring all speeches takes about 15 hours on a CPU and well under an hour on
a GPU, which is used when present; notebooks/05_finbert_colab.ipynb runs
this script on a free Google Colab GPU. Scores are saved in batches to
data/external/finbert_cache/ (not in git), so an interrupted run resumes
where it stopped.

Run from the repository root, in the repository's venv (torch, transformers):
    venv/Scripts/python scripts/score_finbert.py [--threads 16] [--limit N]
"""

import argparse
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "ProsusAI/finbert"
SPEECHES = Path("data/external/bis_speeches/speeches_80.parquet")
CACHE_DIR = Path("data/external/finbert_cache")
OUT_DIR = Path("data/raw/central_bank_texts")
SPEECHES_PER_SHARD = 50
BATCH_SIZE = 64
MAX_TOKENS = 128
MIN_WORDS = 5

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


def sentences(text):
    """Sentences of at least MIN_WORDS words; footnote and heading fragments are dropped."""
    parts = SENTENCE_END.split(re.sub(r"\s+", " ", text))
    return [p for p in parts if len(p.split()) >= MIN_WORDS]


class FinBert:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval().to(self.device)
        labels = self.model.config.id2label
        self.positive = next(i for i, l in labels.items() if l.lower() == "positive")
        self.negative = next(i for i, l in labels.items() if l.lower() == "negative")

    @torch.inference_mode()
    def score(self, texts):
        """(P(positive), P(negative)) per sentence; sorted by length to limit padding."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        probs = [None] * len(texts)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            encoded = self.tokenizer([texts[i] for i in batch], padding=True,
                                     truncation=True, max_length=MAX_TOKENS,
                                     return_tensors="pt").to(self.device)
            p = torch.softmax(self.model(**encoded).logits, dim=-1)
            for i, row in zip(batch, p.tolist()):
                probs[i] = (row[self.positive], row[self.negative])
        return probs


def score_speech(finbert, text):
    sents = sentences(text)
    if not sents:
        return {"sentences": 0}
    probs = pd.DataFrame(finbert.score(sents), columns=["pos", "neg"])
    probs["neu"] = 1 - probs["pos"] - probs["neg"]
    label = probs.idxmax(axis=1)
    return {
        "sentences": len(sents),
        "finbert_tone": (probs["pos"] - probs["neg"]).mean(),
        "finbert_positive_share": (label == "pos").mean(),
        "finbert_negative_share": (label == "neg").mean(),
    }


def aggregate(scores, period):
    cols = ["finbert_tone", "finbert_positive_share", "finbert_negative_share"]
    grouped = scores.dropna(subset=["finbert_tone"]).groupby(["country", period])
    out = grouped[cols].mean()
    out["speeches"] = grouped.size()
    return out.reset_index().round(4)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--limit", type=int, help="score only the first N speeches (timing test)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    speeches = pd.read_parquet(SPEECHES)[: args.limit]
    cache_dir = CACHE_DIR / "test" if args.limit else CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    finbert = FinBert()
    n_shards = -(-len(speeches) // SPEECHES_PER_SHARD)
    started = time.time()
    for shard in range(n_shards):
        path = cache_dir / f"shard_{shard:04d}.csv"
        if path.exists():
            continue
        chunk = speeches.iloc[shard * SPEECHES_PER_SHARD:(shard + 1) * SPEECHES_PER_SHARD]
        rows = [{"url": row.url, **score_speech(finbert, row.full_text)}
                for row in chunk.itertuples()]
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"shard {shard + 1}/{n_shards} done, {(time.time() - started) / 60:.1f} min",
              flush=True)

    scored = pd.concat(pd.read_csv(p) for p in sorted(cache_dir.glob("shard_*.csv")))
    meta = speeches[["url", "country", "date", "speaker", "affiliation", "words"]]
    scores = meta.merge(scored, on="url", how="inner")
    scores["year"] = scores["date"].dt.year
    scores["month"] = scores["date"].dt.strftime("%Y-%m")
    if args.limit:
        print(scores.describe())
        return
    scores.drop(columns=["year", "month"]).round(4).to_csv(
        OUT_DIR / "cb_finbert_speeches.csv", index=False)
    aggregate(scores, "year").to_csv(OUT_DIR / "cb_finbert_annual.csv", index=False)
    aggregate(scores, "month").to_csv(OUT_DIR / "cb_finbert_monthly.csv", index=False)
    print(f"{len(scores)} speeches scored")


if __name__ == "__main__":
    main()

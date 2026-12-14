#!/usr/bin/env python3
"""Generate a tiny synthetic re-ranker dataset in both supported layouts.

    python scripts/make_reranker_sample.py --out dataset/reranker_sample

Writes train.jsonl (grouped: query/positives/negatives), train_pointwise.jsonl
(query/passage/label) and val.jsonl.  It is only for smoke-testing the pipeline
— use real retrieval data (e.g. MS MARCO hard negatives) for actual training.
"""
import argparse
import json
import os
import random

TOPICS = {
    "volcano": "magma erupts through the crust releasing ash and lava",
    "glacier": "slow moving ice sheets carve valleys over centuries",
    "photosynthesis": "plants convert sunlight water and carbon dioxide into sugar",
    "bitcoin": "a decentralised ledger secures digital currency transactions",
    "orchestra": "strings brass and woodwinds perform symphonies under a conductor",
    "monsoon": "seasonal winds bring heavy rainfall across south asia",
    "telescope": "mirrors and lenses gather light from distant galaxies",
    "vaccine": "a weakened antigen trains the immune system to fight disease",
    "cricket": "batsmen score runs while bowlers try to take wickets",
    "compiler": "source code is translated into machine instructions",
    "earthquake": "tectonic plates slip and release seismic waves",
    "espresso": "hot water is forced through finely ground coffee",
}


def passage(topic, rng):
    return f"{TOPICS[topic]}. notes on {topic} number {rng.randrange(10**6)}."


def make(n, rng, topics):
    rows = []
    for _ in range(n):
        t = rng.choice(topics)
        others = [x for x in topics if x != t]
        rows.append({
            "query": f"how does {t} work number {rng.randrange(10**6)}",
            "positives": [passage(t, rng)],
            "negatives": [passage(rng.choice(others), rng) for _ in range(4)],
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=512)
    ap.add_argument("--val", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    topics = sorted(TOPICS)
    train, val = make(a.train, rng, topics), make(a.val, rng, topics)
    dump = lambda name, rows: open(os.path.join(a.out, name), "w").write(
        "".join(json.dumps(r) + "\n" for r in rows))
    dump("train.jsonl", train)
    dump("val.jsonl", val)
    dump("train_pointwise.jsonl", [
        {"query": r["query"], "passage": p, "label": int(i == 0)}
        for r in train for i, p in enumerate(r["positives"] + r["negatives"])
    ])
    print(f"wrote {a.train} train / {a.val} val queries to {a.out}")


if __name__ == "__main__":
    main()

"""Compare three topic models on paired training and held-out paragraph samples."""

from itertools import combinations, product
from math import ceil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from topic_models import (
    PREPROCESSING, coherence, document_map, dominant_topics, fit_topics, make_features,
    matched_stability, party_association, topic_diversity, topic_redundancy, topic_texts,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs/experiments"
TOPIC_COUNTS = [5, 8, 10, 15]
SEEDS = [1, 7, 21, 42, 99]
GROUPS = ["dataset", "model", "number_of_topics", "preprocessing"]


def split_data():
    balanced = pd.read_csv(DATA / "manifestos_balanced.csv")
    full = pd.read_csv(DATA / "manifestos_full.csv")
    if not full["doc_id"].is_unique or not balanced["doc_id"].is_unique:
        raise ValueError("Duplicate paragraph IDs. Rebuild the two datasets.")
    if not balanced["doc_id"].isin(full["doc_id"]).all():
        raise ValueError("Balanced paragraph IDs must come from the full dataset.")
    train, test = train_test_split(
        balanced, test_size=0.20, random_state=42, stratify=balanced["party"]
    )
    # Keep the same held-out IDs in both experiments. Split only the extra rows.
    extra = full[~full["doc_id"].isin(balanced["doc_id"])]
    extra_test_size = ceil(len(full) * 0.20) - len(test)
    if extra_test_size:
        extra_train, extra_test = train_test_split(
            extra, test_size=extra_test_size, random_state=42, stratify=extra["party"]
        )
    else:
        extra_train, extra_test = extra, extra.iloc[:0]
    full_train = pd.concat([train, extra_train])
    full_test = pd.concat([test, extra_test])
    split = full[["doc_id", "party", "page"]].copy()
    split["in_balanced"] = split["doc_id"].isin(balanced["doc_id"])
    split["partition"] = "train"
    split.loc[split["doc_id"].isin(full_test["doc_id"]), "partition"] = "held_out"
    split.to_csv(OUT / "paragraph_split.csv", index=False)
    return {"balanced": (train, test), "full": (full_train, full_test)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    datasets = split_data()
    common_test = datasets["balanced"][1]
    runs, stability, top_words = [], [], []
    total = len(PREPROCESSING) * len(datasets) * 3 * len(TOPIC_COUNTS) * len(SEEDS)

    for mode, dataset in product(PREPROCESSING, datasets):
        train, test = datasets[dataset]
        train_texts = topic_texts(train["text"], mode)
        vocabulary, counts, tfidf = make_features(train_texts)
        train_index = document_map(train_texts)
        test_index = document_map(topic_texts(test["text"], mode))
        common_index = document_map(topic_texts(common_test["text"], mode))
        models = [("LDA", "Count", counts), ("NMF", "Count", counts), ("NMF", "TF-IDF", tfidf)]
        for method, features, matrix in models:
            for k in TOPIC_COUNTS:
                group = {"dataset": dataset, "model": f"{method} + {features}",
                         "number_of_topics": k, "preprocessing": mode}
                by_seed = {}
                for seed in SEEDS:
                    print(f"[{len(runs)+1}/{total}] {mode}, {dataset}, {method} + {features}, k={k}, seed={seed}", flush=True)
                    topics, weights = fit_topics(method, matrix, vocabulary, k, seed)
                    labels = dominant_topics(weights, matrix)
                    by_seed[seed] = topics
                    for topic_id, words in enumerate(topics):
                        top_words.append({
                            **group, "seed": seed, "topic_id": topic_id, "top_words": ", ".join(words),
                        })
                    training = coherence(topics, train_index, len(train))
                    held_out = coherence(topics, test_index, len(test))
                    common = coherence(topics, common_index, len(common_test))
                    runs.append({
                        **group, "seed": seed, "train_rows": len(train), "test_rows": len(test),
                        "party_ami": party_association(labels, train["party"]),
                        "unassigned": (labels < 0).sum(), "vocabulary_size": len(vocabulary),
                        "topic_diversity": topic_diversity(topics), "redundancy": topic_redundancy(topics),
                        "train_npmi": training["npmi"], "held_out_npmi": held_out["npmi"],
                        "npmi_gap": training["npmi"] - held_out["npmi"],
                        "word_coverage": held_out["word_coverage"], "pair_coverage": held_out["pair_coverage"],
                        "topics_scored": held_out["topics_scored"],
                        "common_test_npmi": common["npmi"], "common_pair_coverage": common["pair_coverage"],
                    })
                for first, second in combinations(SEEDS, 2):
                    stability.append({
                        **group, "seed_a": first, "seed_b": second,
                        "stability": matched_stability(by_seed[first], by_seed[second]),
                    })

    results = pd.DataFrame(runs)
    pairs = pd.DataFrame(stability)
    results.to_csv(OUT / "topic_runs.csv", index=False)
    pairs.to_csv(OUT / "topic_stability.csv", index=False)
    pd.DataFrame(top_words).to_csv(OUT / "topic_words.csv", index=False)

    metrics = ["party_ami", "unassigned", "vocabulary_size", "topic_diversity", "redundancy",
               "train_npmi", "held_out_npmi", "npmi_gap",
               "word_coverage", "pair_coverage", "topics_scored", "common_test_npmi", "common_pair_coverage"]
    summary = results.groupby(GROUPS)[metrics].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    matched = pairs.groupby(GROUPS)["stability"].agg(["mean", "std", "count"]).add_prefix("stability_")
    summary = summary.join(matched)
    summary.to_csv(OUT.parent / "topic_evaluation.csv")
    # Pair the same model, dataset, topic count and seed before taking differences.
    paired = results.set_index(GROUPS[:-1] + ["seed", "preprocessing"])[metrics]
    changes = paired.xs("filtered", level="preprocessing") - paired.xs("original", level="preprocessing")
    changes.add_prefix("delta_").to_csv(OUT / "filtered_minus_original.csv")
    print(f"Saved {len(results)} runs and {len(summary)} summaries in {OUT.parent}")


if __name__ == "__main__":
    # Small matrices are faster without many competing BLAS threads.
    with threadpool_limits(limits=1):
        main()

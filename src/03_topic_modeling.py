"""Fit the original eight-topic models on all balanced passages for description."""

from pathlib import Path

import pandas as pd

from topic_models import (
    DISPLAY_TOPICS, PREPROCESSING, coherence, document_map, dominant_topics,
    fit_topics, make_features, party_association, topic_diversity, topic_texts,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def describe_topics(df, mode, output_dir):
    texts = topic_texts(df["text"].fillna(""), mode)
    vocabulary, counts, tfidf = make_features(texts)
    index = document_map(texts)
    topic_table = []
    scores = []
    for method, matrix in [("LDA", counts), ("NMF", tfidf)]:
        topics, weights = fit_topics(method, matrix, vocabulary, DISPLAY_TOPICS, seed=42)
        labels = dominant_topics(weights, matrix)
        df[method.lower() + "_topic"] = labels
        for topic_id, words in enumerate(topics):
            topic_table.append({"method": method, "topic_id": topic_id, "top_words": ", ".join(words)})
        measures = coherence(topics, index, len(texts))
        scores.append({
            "method": method, "topic_diversity": topic_diversity(topics),
            "number_of_topics": DISPLAY_TOPICS, "seed": 42, "in_sample_npmi": measures["npmi"],
            "preprocessing": mode, "party_ami": party_association(labels, df["party"]),
            "unassigned": (labels < 0).sum(),
        })

    suffix = "_filtered" if mode == "filtered" else ""
    pd.DataFrame(topic_table).to_csv(output_dir / f"topics{suffix}.csv", index=False)
    df.to_csv(output_dir / f"documents_with_topics{suffix}.csv", index=False)
    pd.DataFrame(scores).to_csv(output_dir / f"topic_model_scores{suffix}.csv", index=False)
    print(pd.DataFrame(scores).to_string(index=False))


def main():
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    df = pd.read_csv(PROJECT_ROOT / "data/processed/manifestos_balanced.csv")
    for mode in PREPROCESSING:
        describe_topics(df.copy(), mode, output_dir)


if __name__ == "__main__":
    main()


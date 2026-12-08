from pathlib import Path
import re

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from lexicoder import count_matches, load_dictionary

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Small hand-made word lists. These are simple and transparent.
POSITIVE_WORDS = {
    "improve", "improved", "strengthen", "expand", "support", "protect",
    "affordable", "quality", "secure", "safe", "growth", "empower",
    "opportunity", "transparent", "sustainable", "free", "benefit",
    "welfare", "justice", "development", "progress", "inclusive",
}

NEGATIVE_WORDS = {
    "crisis", "poverty", "unemployment", "corruption", "violence",
    "discrimination", "inflation", "attack", "deprivation", "failure",
    "fraud", "unsafe", "hunger", "malnutrition", "pollution", "disaster",
    "exploitation", "inequality", "injustice", "weak", "decline",
}

# A sensitivity check for two issue names from the review.
ISSUE_WORDS = {"poverty", "unemployment"}


def tokenize(text):
    return re.findall(r"\b[a-z][a-z]+\b", str(text).lower())


def sentiment_score(text):
    words = tokenize(text)
    positive_count = sum(1 for word in words if word in POSITIVE_WORDS)
    negative_count = sum(1 for word in words if word in NEGATIVE_WORDS)

    return score_counts(positive_count, negative_count)


def score_counts(positive_count, negative_count):
    # Both dictionaries use the pilot's scoring formula and thresholds.
    score = (positive_count - negative_count) / (positive_count + negative_count + 1)

    if score > 0.05:
        label = "positive"
    elif score < -0.05:
        label = "negative"
    else:
        label = "neutral"

    return positive_count, negative_count, score, label


def write_sentiment_examples(comparison, output_dir):
    """Sample up to three different manifestos for each pair of labels."""
    samples = []
    shuffled = comparison.sample(frac=1, random_state=42)
    for (pilot, lsd), group in shuffled.groupby(["sentiment_label", "lsd_label"]):
        if pilot == lsd:
            relationship = "same label"
        elif "neutral" in (pilot, lsd):
            relationship = "neutral and polar"
        else:
            relationship = "opposite polarity"
        selected = group.drop_duplicates(["party", "year"]).head(3).copy()
        selected.insert(0, "relationship", relationship)
        selected.insert(1, "passages_with_these_labels", len(group))
        selected["pilot_positive_terms"] = selected["text"].map(
            lambda text: ", ".join(word for word in tokenize(text) if word in POSITIVE_WORDS)
        )
        selected["pilot_negative_terms"] = selected["text"].map(
            lambda text: ", ".join(word for word in tokenize(text) if word in NEGATIVE_WORDS)
        )
        samples.append(selected)
    examples = pd.concat(samples, ignore_index=True)
    path = output_dir / "sentiment_examples.csv"
    examples.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(examples)} passage examples to {path}")


def compare_dictionaries(df, output_dir):
    dictionary = load_dictionary()
    vocabulary = set()
    lsd_vocabulary = set()
    results = []
    for text in df["text"]:
        vocabulary.update(tokenize(text))
        counts, covered = count_matches(text, dictionary)
        lsd_vocabulary.update(covered)
        # Negated phrases have already been excluded from the plain counts.
        positive = counts["positive"] + counts["neg_negative"]
        negative = counts["negative"] + counts["neg_positive"]
        _, _, score, label = score_counts(positive, negative)
        results.append({
            "lsd_positive": positive, "lsd_negative": negative,
            "lsd_negated_positive": counts["neg_positive"],
            "lsd_negated_negative": counts["neg_negative"],
            "lsd_score": score, "lsd_label": label,
        })

    comparison = df.join(pd.DataFrame(results, index=df.index))
    comparison["agreement"] = comparison["sentiment_label"] == comparison["lsd_label"]
    comparison.to_csv(output_dir / "sentiment_comparison.csv", index=False)
    comparison.loc[~comparison["agreement"]].to_csv(output_dir / "sentiment_disagreements.csv", index=False)
    write_sentiment_examples(comparison, output_dir)

    parties = comparison.groupby("party").agg(
        passages=("doc_id", "size"), original_mean=("sentiment_score", "mean"),
        lsd_mean=("lsd_score", "mean"), agreement=("agreement", "mean"),
    )
    parties["difference_lsd_minus_original"] = parties["lsd_mean"] - parties["original_mean"]
    parties["original_rank"] = parties["original_mean"].rank(ascending=False)
    parties["lsd_rank"] = parties["lsd_mean"].rank(ascending=False)
    parties.to_csv(output_dir / "sentiment_party_comparison.csv")

    labels = ["negative", "neutral", "positive"]
    table = pd.crosstab(comparison["sentiment_label"], comparison["lsd_label"])
    table.reindex(index=labels, columns=labels, fill_value=0).to_csv(output_dir / "sentiment_confusion.csv")
    agreement = comparison["agreement"].mean()
    metrics = {
        "passages": len(df), "agreement": agreement, "disagreement": 1 - agreement,
        "cohen_kappa": cohen_kappa_score(comparison["sentiment_label"], comparison["lsd_label"]),
        "passage_spearman": comparison["sentiment_score"].corr(comparison["lsd_score"], method="spearman"),
        "party_spearman": parties["original_mean"].corr(parties["lsd_mean"], method="spearman"),
    }
    pd.DataFrame([metrics]).to_csv(output_dir / "sentiment_agreement.csv", index=False)

    original_words = vocabulary & (POSITIVE_WORDS | NEGATIVE_WORDS)
    coverage = []
    for name, words, hits in [
        ("Original", original_words, comparison["positive_words"] + comparison["negative_words"]),
        ("LSD2015", lsd_vocabulary & vocabulary, comparison["lsd_positive"] + comparison["lsd_negative"]),
    ]:
        coverage.append({
            "method": name, "unique_words": len(vocabulary), "matched_unique_words": len(words),
            "vocabulary_coverage": len(words) / len(vocabulary),
            "passages": len(df), "matched_passages": (hits > 0).sum(),
            "passage_coverage": (hits > 0).mean(),
        })
    pd.DataFrame(coverage).to_csv(output_dir / "sentiment_coverage.csv", index=False)
    print(parties.to_string())


def check_issue_words(df, output_dir):
    # Keep the positive counts and all other negative words unchanged.
    audit = df[["doc_id", "party", "sentiment_score", "sentiment_label"]].copy()
    audit["issue_hits"] = df["text"].apply(
        lambda text: sum(word in ISSUE_WORDS for word in tokenize(text))
    )
    negatives = df["negative_words"] - audit["issue_hits"]
    scores = [score_counts(p, n) for p, n in zip(df["positive_words"], negatives)]
    audit["without_issues_score"] = [row[2] for row in scores]
    audit["without_issues_label"] = [row[3] for row in scores]
    audit["changed"] = audit["sentiment_label"] != audit["without_issues_label"]
    audit["negative_before"] = audit["sentiment_label"] == "negative"
    audit["negative_after"] = audit["without_issues_label"] == "negative"
    audit.to_csv(output_dir / "issue_word_audit.csv", index=False)
    summary = audit.groupby("party").agg(
        passages=("doc_id", "size"), issue_hits=("issue_hits", "sum"),
        changed_labels=("changed", "sum"), negative_before=("negative_before", "sum"),
        negative_after=("negative_after", "sum"), original_mean=("sentiment_score", "mean"),
        without_issues_mean=("without_issues_score", "mean"),
    )
    summary.to_csv(output_dir / "issue_word_summary.csv")


def main():
    input_path = PROJECT_ROOT / "data" / "processed" / "manifestos_balanced.csv"
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = pd.read_csv(input_path)

    scores = df["text"].apply(sentiment_score)
    df[["positive_words", "negative_words", "sentiment_score", "sentiment_label"]] = pd.DataFrame(
        scores.tolist(),
        index=df.index,
    )

    by_party = (
        df.groupby("party")["sentiment_score"]
        .mean()
        .reset_index()
        .sort_values("sentiment_score", ascending=False)
    )

    by_policy_area = (
        df.groupby("policy_area")["sentiment_score"]
        .mean()
        .reset_index()
        .sort_values("sentiment_score", ascending=False)
    )

    df.to_csv(output_dir / "sentiment_scores.csv", index=False)
    by_party.to_csv(output_dir / "sentiment_by_party.csv", index=False)
    by_policy_area.to_csv(output_dir / "sentiment_by_policy_area.csv", index=False)
    compare_dictionaries(df, output_dir)
    check_issue_words(df, output_dir)

    print("Saved sentiment outputs in the outputs folder.")
    print(by_party.to_string(index=False))


if __name__ == "__main__":
    main()


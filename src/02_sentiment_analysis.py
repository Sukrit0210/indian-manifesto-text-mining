from pathlib import Path
import re

import pandas as pd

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


def tokenize(text):
    return re.findall(r"\b[a-z][a-z]+\b", str(text).lower())


def sentiment_score(text):
    words = tokenize(text)
    positive_count = sum(1 for word in words if word in POSITIVE_WORDS)
    negative_count = sum(1 for word in words if word in NEGATIVE_WORDS)

    # Adding 1 prevents division by zero for neutral paragraphs.
    score = (positive_count - negative_count) / (positive_count + negative_count + 1)

    if score > 0.05:
        label = "positive"
    elif score < -0.05:
        label = "negative"
    else:
        label = "neutral"

    return positive_count, negative_count, score, label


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

    print("Saved sentiment outputs in the outputs folder.")
    print(by_party.to_string(index=False))


if __name__ == "__main__":
    main()


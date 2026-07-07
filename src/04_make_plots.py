from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("MPLCONFIGDIR", str((PROJECT_ROOT / ".matplotlib-cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_bar_chart(data, title, ylabel, output_path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data.plot(kind="bar", ax=ax, color="#4C78A8")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "manifestos_balanced.csv"
    output_dir = PROJECT_ROOT / "outputs"
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    sentiment_by_party = pd.read_csv(output_dir / "sentiment_by_party.csv")
    topic_scores = pd.read_csv(output_dir / "topic_model_scores.csv")
    documents_with_topics = pd.read_csv(output_dir / "documents_with_topics.csv")

    save_bar_chart(
        df["party"].value_counts().sort_index(),
        "Rows by Party in Balanced Dataset",
        "Rows",
        figure_dir / "rows_by_party.png",
    )

    save_bar_chart(
        df["policy_area"].value_counts().head(10),
        "Most Common Weak Policy Labels",
        "Rows",
        figure_dir / "policy_labels.png",
    )

    save_bar_chart(
        sentiment_by_party.set_index("party")["sentiment_score"],
        "Average Sentiment Score by Party",
        "Average sentiment score",
        figure_dir / "sentiment_by_party.png",
    )

    save_bar_chart(
        topic_scores.set_index("method")["topic_diversity"],
        "Topic Diversity by Method",
        "Topic diversity",
        figure_dir / "topic_diversity.png",
    )

    topic_party_table = pd.crosstab(documents_with_topics["party"], documents_with_topics["nmf_topic"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    image = ax.imshow(topic_party_table.values, cmap="Blues", aspect="auto")
    ax.set_title("NMF Topic Distribution by Party")
    ax.set_xlabel("NMF topic")
    ax.set_ylabel("Party")
    ax.set_xticks(range(len(topic_party_table.columns)))
    ax.set_xticklabels(topic_party_table.columns)
    ax.set_yticks(range(len(topic_party_table.index)))
    ax.set_yticklabels(topic_party_table.index)

    for i in range(topic_party_table.shape[0]):
        for j in range(topic_party_table.shape[1]):
            value = int(topic_party_table.iloc[i, j])
            if value > 0:
                ax.text(j, i, value, ha="center", va="center", fontsize=8)

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(figure_dir / "nmf_topics_by_party.png", dpi=180)
    plt.close(fig)

    print(f"Saved figures in {figure_dir}")


if __name__ == "__main__":
    main()


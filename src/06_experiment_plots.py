"""Plot the dictionary comparison and the repeated topic experiments."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIGURES = OUT / "figures"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


COLORS = ["#285981", "#b54d23", "#13806a"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_samples():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sizes = {}
    for name, color in zip(["full", "balanced"], COLORS):
        df = pd.read_csv(ROOT / f"data/processed/manifestos_{name}.csv")
        sizes[name] = df["party"].value_counts()
        axes[1].hist(df["word_count"], bins=range(20, 191, 10), histtype="step",
                     linewidth=2, label=name, color=color)
    pd.DataFrame(sizes).sort_index().plot.bar(ax=axes[0], color=COLORS[:2], rot=0)
    axes[0].set(title="Sample size by party", xlabel="", ylabel="Passages")
    axes[1].set(title="Passage length", xlabel="Words", ylabel="Passages")
    axes[1].legend()
    save(fig, "sample_comparison.png")


def plot_sentiment():
    parties = pd.read_csv(OUT / "sentiment_party_comparison.csv", index_col="party")
    table = pd.read_csv(OUT / "sentiment_confusion.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    means = parties[["original_mean", "lsd_mean"]].copy()
    means.columns = ["Original 43", "LSD2015"]
    means.plot.bar(ax=axes[0], rot=0, color=COLORS[:2])
    axes[0].axhline(0, linewidth=0.7, color="black")
    axes[0].set(title="Mean score by party", ylabel="Sentiment score", xlabel="")
    axes[1].imshow(table, cmap="Blues")
    axes[1].set_xticks(range(3), labels=table.columns)
    axes[1].set_yticks(range(3), labels=table.index)
    axes[1].set(title="Labels on the same passages", xlabel="LSD2015", ylabel="Original 43")
    for i in range(3):
        for j in range(3):
            count = table.iloc[i, j]
            color = "white" if count > table.values.max() * 0.6 else "black"
            axes[1].text(j, i, str(count), ha="center", va="center", color=color)
    save(fig, "dictionary_comparison.png")


def plot_topics(summary, mode):
    metrics = [
        ("held_out_npmi", "Held-out coherence (NPMI)"),
        ("common_test_npmi", "Common test coherence (NPMI)"),
        ("topic_diversity", "Top-word diversity"),
        ("stability", "Matched topic stability"),
        ("redundancy", "Within-run redundancy"),
        ("party_ami", "Party association (training AMI)"),
    ]
    rows = summary[summary["preprocessing"] == mode]
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True)
    for ax, (metric, title) in zip(axes.flat, metrics):
        for dataset, style in [("balanced", "-"), ("full", "--")]:
            subset = rows[rows["dataset"] == dataset]
            for color, (model, group) in zip(COLORS, subset.groupby("model")):
                group = group.sort_values("number_of_topics")
                ax.errorbar(group["number_of_topics"], group[metric + "_mean"],
                            yerr=group[metric + "_std"], fmt="o" + style, color=color,
                            markersize=4, capsize=2, label=f"{model}, {dataset}")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(sorted(rows["number_of_topics"].unique()))
        ax.grid(axis="y", alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel("Number of topics")
    fig.suptitle(f"Topic experiments ({mode}) · mean ± SD across runs or seed pairs", fontsize=14)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    save(fig, f"topic_experiments_{mode}.png")


def plot_filter_effect():
    changes = pd.read_csv(OUT / "experiments/filtered_minus_original.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row")
    for col, dataset in enumerate(["balanced", "full"]):
        subset = changes[changes["dataset"] == dataset]
        for row, metric in enumerate(["delta_party_ami", "delta_held_out_npmi"]):
            ax = axes[row, col]
            ax.axhline(0, color="gray", lw=1)
            for color, (model, group) in zip(COLORS, subset.groupby("model")):
                stats = group.groupby("number_of_topics")[metric].agg(["mean", "std"])
                ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], fmt="o-",
                            capsize=3, color=color, label=model)
            ax.set_xticks(sorted(subset["number_of_topics"].unique()))
        axes[0, col].set_title(dataset.capitalize() + " sample")
        axes[1, col].set_xlabel("Number of topics")
    axes[0, 0].set_ylabel("Change in party association (AMI)")
    axes[1, 0].set_ylabel("Change in held-out NPMI")
    fig.suptitle("Removing party and state names · filtered minus original, mean ± SD across five seeds")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    save(fig, "name_filter_effect.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_samples()
    plot_sentiment()
    summary = pd.read_csv(OUT / "topic_evaluation.csv")
    for mode in summary["preprocessing"].unique():
        plot_topics(summary, mode)
    plot_filter_effect()
    print(f"Saved experiment figures in {FIGURES}")


if __name__ == "__main__":
    main()

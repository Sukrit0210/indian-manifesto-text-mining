from pathlib import Path

import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


NUMBER_OF_TOPICS = 8
TOP_WORDS = 10


def get_top_words(model, feature_names, top_words):
    topic_rows = []

    for topic_id, topic in enumerate(model.components_):
        top_word_ids = topic.argsort()[::-1][:top_words]
        words = [feature_names[i] for i in top_word_ids]
        topic_rows.append({"topic_id": topic_id, "top_words": ", ".join(words)})

    return topic_rows


def topic_diversity(topic_rows):
    all_words = []
    for row in topic_rows:
        all_words.extend(row["top_words"].split(", "))
    return len(set(all_words)) / len(all_words)


def run_lda(texts):
    vectorizer = CountVectorizer(stop_words="english", min_df=1, max_df=0.90)
    matrix = vectorizer.fit_transform(texts)

    lda = LatentDirichletAllocation(
        n_components=NUMBER_OF_TOPICS,
        random_state=42,
        max_iter=50,
    )
    document_topics = lda.fit_transform(matrix)
    topic_rows = get_top_words(lda, vectorizer.get_feature_names_out(), TOP_WORDS)

    return topic_rows, document_topics


def run_nmf(texts):
    vectorizer = TfidfVectorizer(stop_words="english", min_df=1, max_df=0.90)
    matrix = vectorizer.fit_transform(texts)

    nmf = NMF(
        n_components=NUMBER_OF_TOPICS,
        random_state=42,
        init="nndsvda",
        max_iter=500,
    )
    document_topics = nmf.fit_transform(matrix)
    topic_rows = get_top_words(nmf, vectorizer.get_feature_names_out(), TOP_WORDS)

    return topic_rows, document_topics


def main():
    input_path = PROJECT_ROOT / "data" / "processed" / "manifestos_balanced.csv"
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = pd.read_csv(input_path)
    texts = df["text"].fillna("").astype(str).tolist()

    lda_topics, lda_document_topics = run_lda(texts)
    nmf_topics, nmf_document_topics = run_nmf(texts)

    topic_table = []
    for row in lda_topics:
        topic_table.append({"method": "LDA", **row})
    for row in nmf_topics:
        topic_table.append({"method": "NMF", **row})

    topic_table = pd.DataFrame(topic_table)
    topic_table.to_csv(output_dir / "topics.csv", index=False)

    df["lda_topic"] = lda_document_topics.argmax(axis=1)
    df["nmf_topic"] = nmf_document_topics.argmax(axis=1)
    df.to_csv(output_dir / "documents_with_topics.csv", index=False)

    scores = pd.DataFrame(
        [
            {"method": "LDA", "topic_diversity": topic_diversity(lda_topics)},
            {"method": "NMF", "topic_diversity": topic_diversity(nmf_topics)},
        ]
    )
    scores.to_csv(output_dir / "topic_model_scores.csv", index=False)

    print("Saved topic modeling outputs in the outputs folder.")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()


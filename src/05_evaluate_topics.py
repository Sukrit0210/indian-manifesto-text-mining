from itertools import combinations
from pathlib import Path
import math
import re

import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

NUMBER_OF_TOPICS = 10
TOP_WORDS = 10
RANDOM_SEEDS = [1, 7, 21, 42, 99]


def tokenize(text):
    return re.findall(r"\b[a-z][a-z]+\b", str(text).lower())


def get_topic_words(model, feature_names):
    topic_words = []

    for topic in model.components_:
        top_word_ids = topic.argsort()[::-1][:TOP_WORDS]
        words = [feature_names[i] for i in top_word_ids]
        topic_words.append(words)

    return topic_words


def topic_diversity(topic_words):
    all_words = []

    for words in topic_words:
        all_words.extend(words)

    return len(set(all_words)) / len(all_words)


def build_word_document_map(texts):
    word_document_map = {}

    for document_id, text in enumerate(texts):
        words = set(tokenize(text))

        for word in words:
            if word not in word_document_map:
                word_document_map[word] = set()
            word_document_map[word].add(document_id)

    return word_document_map


def npmi_for_word_pair(word_a, word_b, word_document_map, number_of_documents):
    docs_a = word_document_map.get(word_a, set())
    docs_b = word_document_map.get(word_b, set())
    docs_ab = docs_a.intersection(docs_b)

    if len(docs_ab) == 0:
        return 0

    probability_a = len(docs_a) / number_of_documents
    probability_b = len(docs_b) / number_of_documents
    probability_ab = len(docs_ab) / number_of_documents

    if probability_ab == 1:
        return 1

    pmi = math.log(probability_ab / (probability_a * probability_b))
    npmi = pmi / (-math.log(probability_ab))

    return npmi


def topic_npmi(topic_words, texts):
    word_document_map = build_word_document_map(texts)
    number_of_documents = len(texts)
    topic_scores = []

    for words in topic_words:
        pair_scores = []

        for word_a, word_b in combinations(words, 2):
            score = npmi_for_word_pair(word_a, word_b, word_document_map, number_of_documents)
            pair_scores.append(score)

        topic_scores.append(sum(pair_scores) / len(pair_scores))

    return sum(topic_scores) / len(topic_scores)


def jaccard_similarity(words_a, words_b):
    set_a = set(words_a)
    set_b = set(words_b)

    return len(set_a.intersection(set_b)) / len(set_a.union(set_b))


def model_stability(all_seed_topics):
    seed_scores = []

    for first_topics, second_topics in combinations(all_seed_topics, 2):
        best_matches = []

        for first_topic in first_topics:
            similarities = []

            for second_topic in second_topics:
                similarities.append(jaccard_similarity(first_topic, second_topic))

            best_matches.append(max(similarities))

        seed_scores.append(sum(best_matches) / len(best_matches))

    return sum(seed_scores) / len(seed_scores)


def train_lda(texts, random_seed):
    vectorizer = CountVectorizer(stop_words="english", min_df=1, max_df=0.90)
    matrix = vectorizer.fit_transform(texts)

    model = LatentDirichletAllocation(
        n_components=NUMBER_OF_TOPICS,
        random_state=random_seed,
        max_iter=50,
    )
    model.fit(matrix)

    return get_topic_words(model, vectorizer.get_feature_names_out())


def train_nmf(texts, random_seed):
    vectorizer = TfidfVectorizer(stop_words="english", min_df=1, max_df=0.90)
    matrix = vectorizer.fit_transform(texts)

    model = NMF(
        n_components=NUMBER_OF_TOPICS,
        random_state=random_seed,
        init="nndsvda",
        max_iter=500,
    )
    model.fit(matrix)

    return get_topic_words(model, vectorizer.get_feature_names_out())


def evaluate_model(method_name, training_function, texts):
    all_seed_topics = []

    for seed in RANDOM_SEEDS:
        topic_words = training_function(texts, seed)
        all_seed_topics.append(topic_words)

    main_topics = all_seed_topics[0]

    return {
        "method": method_name,
        "number_of_topics": NUMBER_OF_TOPICS,
        "topic_diversity": topic_diversity(main_topics),
        "mean_npmi": topic_npmi(main_topics, texts),
        "stability": model_stability(all_seed_topics),
    }


def main():
    input_path = PROJECT_ROOT / "data" / "processed" / "manifestos_balanced.csv"
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = pd.read_csv(input_path)
    texts = df["text"].fillna("").astype(str).tolist()

    results = [
        evaluate_model("LDA", train_lda, texts),
        evaluate_model("NMF", train_nmf, texts),
    ]

    results_df = pd.DataFrame(results)
    output_path = output_dir / "topic_evaluation.csv"
    results_df.to_csv(output_path, index=False)

    print(f"Saved topic evaluation: {output_path}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()

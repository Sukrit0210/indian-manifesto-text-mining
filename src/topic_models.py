"""Shared settings for the eight-topic example and the held-out experiments."""

from itertools import combinations
import math
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import adjusted_mutual_info_score


TOP_WORDS = 10
DISPLAY_TOPICS = 8
PREPROCESSING = ["original", "filtered"]

# Match the full name before shorter aliases. Keep general words like
# "national", "west", "party", "state" and "India" outside these names.
PARTIES = [
    "bharatiya janata party", "indian national congress",
    "all india trinamool congress", "trinamool congress",
    "communist party of india (marxist)", "communist party of india marxist",
    "bjp", "congress", "cpi(m)", "cpi (m)", "cpi-m", "cpim", "cpi",
    "tmc", "aitc", "trinamool", "inc",
]
STATES = [
    "andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh",
    "goa", "gujarat", "haryana", "himachal pradesh", "jharkhand", "karnataka",
    "kerala", "madhya pradesh", "maharashtra", "manipur", "meghalaya",
    "mizoram", "nagaland", "odisha", "orissa", "punjab", "rajasthan",
    "sikkim", "tamil nadu", "telangana", "tripura", "uttar pradesh",
    "uttarakhand", "west bengal", "bengal",
]
NAMES = sorted(PARTIES + STATES, key=len, reverse=True)
NAME_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(name).replace(r"\ ", r"\s+") for name in NAMES) + r")(?!\w)",
    re.IGNORECASE,
)


def topic_texts(texts, mode):
    if mode == "original":
        return list(texts)
    if mode == "filtered":
        return [NAME_PATTERN.sub(" ", text) for text in texts]
    raise ValueError(f"Unknown preprocessing mode: {mode}")


def dominant_topics(weights, matrix):
    # Empty rows and all-zero NMF weights have no meaningful dominant topic.
    labels = weights.argmax(axis=1)
    empty = (np.asarray(matrix.sum(axis=1)).ravel() == 0) | (weights.sum(axis=1) == 0)
    labels[empty] = -1
    return labels


def party_association(labels, parties):
    valid = labels >= 0
    if not valid.any():
        return np.nan
    return adjusted_mutual_info_score(np.asarray(parties)[valid], labels[valid])


def make_features(texts):
    # Fit one vocabulary so count and TF-IDF models see the same terms.
    vectorizer = CountVectorizer(stop_words="english", max_df=0.90)
    counts = vectorizer.fit_transform(texts)
    tfidf = TfidfTransformer().fit_transform(counts)
    return vectorizer.get_feature_names_out(), counts, tfidf


def fit_topics(method, matrix, vocabulary, k, seed):
    if method == "LDA":
        model = LatentDirichletAllocation(n_components=k, random_state=seed, max_iter=50)
    elif method == "NMF":
        model = NMF(n_components=k, random_state=seed, init="nndsvda", max_iter=2000)
    else:
        raise ValueError(f"Unknown topic model: {method}")
    document_topics = model.fit_transform(matrix)
    topics = []
    for weights in model.components_:
        indices = weights.argsort()[::-1][:TOP_WORDS]
        topics.append(vocabulary[indices].tolist())
    return topics, document_topics


def topic_diversity(topics):
    words = [word for topic in topics for word in topic]
    return len(set(words)) / len(words)


def jaccard(a, b):
    return len(set(a) & set(b)) / len(set(a) | set(b))


def topic_redundancy(topics):
    return np.mean([jaccard(a, b) for a, b in combinations(topics, 2)])


def matched_stability(first, second):
    # Match each topic to exactly one topic from the other run.
    similarities = np.array([[jaccard(a, b) for b in second] for a in first])
    rows, columns = linear_sum_assignment(similarities, maximize=True)
    return similarities[rows, columns].mean()


def document_map(texts):
    # Use the vectorizer's token rules, including numerical terms.
    analyze = CountVectorizer(stop_words="english").build_analyzer()
    index = {}
    for i, text in enumerate(texts):
        for word in set(analyze(text)):
            index.setdefault(word, set()).add(i)
    return index


def npmi_for_word_pair(word_a, word_b, index, n):
    a = index.get(word_a)
    b = index.get(word_b)
    if not a or not b:
        return None  # At least one word is absent from the reference corpus.
    joint = len(a & b)
    if joint == 0:
        return -1.0
    if joint == n:
        return None  # The normalizing denominator would be zero.
    pmi = math.log(joint * n / (len(a) * len(b)))
    return pmi / -math.log(joint / n)


def coherence(topics, index, n):
    """Average within each topic, then across topics with observable word pairs."""
    means = []
    total_pairs = scored_pairs = 0
    for topic in topics:
        scores = []
        for a, b in combinations(topic, 2):
            total_pairs += 1
            value = npmi_for_word_pair(a, b, index, n)
            if value is not None:
                scores.append(value)
        if scores:
            scored_pairs += len(scores)
            means.append(np.mean(scores))
    terms = {word for topic in topics for word in topic}
    return {
        "npmi": np.mean(means) if means else np.nan,
        "word_coverage": len(terms.intersection(index)) / len(terms),
        "pair_coverage": scored_pairs / total_pairs,
        "topics_scored": len(means),
    }

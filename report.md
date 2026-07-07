# Text Mining Indian Election Manifestos

## 1. Introduction

This project analyzes the 2024 Indian election manifestos of BJP, Congress, CPI(M), and TMC using simple Natural Language Processing methods. The main goal is to convert political manifesto PDFs into a clean text dataset and then study the dataset using sentiment analysis and topic modeling.

Political manifestos are useful for text mining because they contain promises, policy positions, criticism, achievements, and future plans. They are not the same as product reviews or social media comments, but they still contain language that can be studied for sentiment, themes, and repeated policy ideas.

This project follows a beginner-friendly approach. The code avoids very complex models and keeps the analysis transparent. Each step can be inspected directly: PDF extraction, text cleaning, weak policy labeling, sentiment scoring, topic modeling, and evaluation.

## 2. Objectives

The objectives of the project are:

1. Build a paragraph-level dataset from manifesto PDFs.
2. Clean extracted PDF text and remove obvious noise.
3. Assign simple keyword-based policy labels to manifesto paragraphs.
4. Perform lexicon-based sentiment analysis.
5. Compare topic modeling methods using LDA and NMF.
6. Evaluate topic models using topic diversity, NPMI coherence, and topic stability.
7. Create simple charts that summarize the results.

## 3. Data Sources

The project uses four manifesto PDFs from the 2024 Indian general election.

| Party | Document |
| --- | --- |
| BJP | BJP 2024 manifesto |
| Congress | Congress 2024 manifesto |
| CPI(M) | CPI(M) 2024 manifesto |
| TMC | TMC 2024 manifesto |

The original PDF files are kept locally in:

```text
data/raw/
```

The extracted CSV files are generated in:

```text
data/processed/
```

The output tables and figures are generated in:

```text
outputs/
```

## 4. Dataset Construction

The dataset is created by the script:

```text
src/01_build_dataset.py
```

The dataset construction process follows these steps:

1. Open each manifesto PDF.
2. Skip cover pages, contents pages, and introductory pages.
3. Extract text from each remaining page.
4. Normalize text to reduce PDF extraction problems.
5. Remove page numbers, headings, table-of-contents fragments, and other noisy lines.
6. Join lines into paragraph-like chunks.
7. Remove paragraphs that are too short, too long, or clearly garbled.
8. Assign a weak policy label using keyword matching.
9. Save both a full dataset and a balanced dataset.

The project creates two main datasets.

| Dataset | Description |
| --- | --- |
| `manifestos_full.csv` | All extracted manifesto paragraphs after cleaning |
| `manifestos_balanced.csv` | Equal number of paragraphs sampled from each party |

The full dataset contains 968 rows.

| Party | Rows in Full Dataset |
| --- | ---: |
| BJP | 262 |
| Congress | 247 |
| CPI(M) | 208 |
| TMC | 251 |

The balanced dataset contains 832 rows, with 208 rows from each party.

| Party | Rows in Balanced Dataset |
| --- | ---: |
| BJP | 208 |
| Congress | 208 |
| CPI(M) | 208 |
| TMC | 208 |

The balanced dataset is used for most analysis so that one party does not dominate the results simply because more text was extracted from its manifesto.

The average paragraph length in the balanced dataset is about 57.6 words. The shortest accepted paragraph has 25 words, and the longest accepted paragraph has 143 words.

![Rows by party](outputs/figures/rows_by_party.png)

## 5. Weak Policy Labels

Each paragraph is assigned a simple policy label using keyword matching. For example, if a paragraph contains words such as "health", "hospital", "medicine", or "healthcare", it may be labeled as `health`.

These labels are called weak labels because they are generated automatically and are not manually verified expert labels.

Examples of policy labels used in the project:

| Policy Label | Example Keywords |
| --- | --- |
| economy | economy, growth, tax, investment, market |
| employment | jobs, employment, skill, livelihood |
| health | health, hospital, medicine, healthcare |
| education | education, school, student, university |
| agriculture | farmer, crop, irrigation, rural |
| welfare | welfare, poverty, ration, housing |
| governance | constitution, democracy, law, corruption |
| infrastructure | road, railway, airport, transport |
| climate | climate, environment, pollution, renewable |
| social_justice | caste, dalit, adivasi, minority, reservation |

The most common weak policy labels in the balanced dataset are shown below.

| Policy Area | Rows |
| --- | ---: |
| general | 171 |
| economy | 115 |
| governance | 94 |
| employment | 74 |
| education | 64 |
| infrastructure | 59 |
| health | 54 |
| social_justice | 54 |
| agriculture | 53 |
| welfare | 51 |
| climate | 43 |

The large number of `general` rows means that many manifesto paragraphs discuss broad commitments or mixed policy ideas that do not strongly match one specific keyword group.

![Policy labels](outputs/figures/policy_labels.png)

## 6. Sentiment Analysis Method

The sentiment analysis uses a small manually created lexicon. The lexicon contains two groups of words:

1. Positive words
2. Negative words

For each paragraph, the code counts how many positive and negative words appear. The sentiment score is calculated as:

```text
sentiment score = (positive words - negative words) / (positive words + negative words + 1)
```

The `+1` prevents division by zero when a paragraph contains no words from either list.

The sentiment label is assigned as follows:

| Score Range | Label |
| --- | --- |
| Greater than 0.05 | positive |
| Less than -0.05 | negative |
| Between -0.05 and 0.05 | neutral |

This is a simple sentiment method. It is useful because it is easy to understand, but it cannot understand sarcasm, context, negation, or complex political meaning.

## 7. Sentiment Results

The balanced dataset contains:

| Sentiment Label | Rows |
| --- | ---: |
| positive | 383 |
| neutral | 408 |
| negative | 41 |

Most paragraphs are positive or neutral. This is expected because election manifestos usually focus on promises, achievements, welfare plans, development plans, and future commitments.

Average sentiment score by party:

| Party | Average Sentiment Score |
| --- | ---: |
| BJP | 0.402 |
| TMC | 0.234 |
| CPI(M) | 0.171 |
| Congress | 0.136 |

In this lexicon-based analysis, BJP has the highest average sentiment score, followed by TMC, CPI(M), and Congress. This does not mean that one manifesto is objectively better or more positive. It means that, according to this specific word list, BJP paragraphs contain more positive words relative to negative words.

![Sentiment by party](outputs/figures/sentiment_by_party.png)

The sentiment label distribution by party is:

| Party | Positive | Neutral | Negative |
| --- | ---: | ---: | ---: |
| BJP | 138 | 67 | 3 |
| CPI(M) | 79 | 116 | 13 |
| Congress | 72 | 120 | 16 |
| TMC | 94 | 105 | 9 |

BJP has the highest number of positive-labeled paragraphs and the lowest number of negative-labeled paragraphs in the balanced sample. Congress and CPI(M) have more neutral paragraphs, which may reflect more policy discussion, criticism, or mixed framing according to this simple lexicon.

Average sentiment by policy area:

| Policy Area | Average Sentiment Score |
| --- | ---: |
| welfare | 0.366 |
| infrastructure | 0.346 |
| economy | 0.292 |
| health | 0.288 |
| employment | 0.280 |
| education | 0.269 |
| climate | 0.256 |
| agriculture | 0.239 |
| general | 0.212 |
| social_justice | 0.134 |
| governance | 0.028 |

Welfare and infrastructure have the highest sentiment scores. Governance has the lowest average sentiment score, which may happen because governance paragraphs often include words related to problems, corruption, rights, law, institutional failures, or criticism.

## 8. Topic Modeling Method

Topic modeling is used to find groups of words that appear together across manifesto paragraphs. The project compares two topic modeling methods:

| Method | Input Representation | Basic Idea |
| --- | --- | --- |
| LDA | Count vectors | Finds topics as probability distributions over words |
| NMF | TF-IDF vectors | Finds topic components from important weighted words |

The main topic modeling script creates 8 topics for interpretation and visualization:

```text
src/03_topic_modeling.py
```

For each model, the script extracts the top 10 words from each topic and saves them in:

```text
outputs/topics.csv
```

## 9. Topic Modeling Results

Topic diversity is used as a simple metric.

```text
topic diversity = unique top words / total top words
```

Higher topic diversity means the model repeats fewer words across topics.

For the 8-topic model:

| Method | Topic Diversity |
| --- | ---: |
| LDA | 0.663 |
| NMF | 0.925 |

NMF has higher topic diversity than LDA. This means the NMF topics are more distinct from each other.

![Topic diversity](outputs/figures/topic_diversity.png)

The 8 NMF topics are easier to interpret than the LDA topics. A simple interpretation of the NMF topic words is:

| NMF Topic | Top Words | Possible Interpretation |
| ---: | --- | --- |
| 0 | water, congress, ensure, india, state, act, public, private, national, infrastructure | public services, water, and infrastructure |
| 1 | bjp, government, union, led, crore, bengal, lakh, people, states | party and government references |
| 2 | workers, security, wages, urban, migrant, work, social, benefits | labour and social security |
| 3 | education, students, higher, SC, OBC, ST, scholarships, schools | education and access |
| 4 | health, healthcare, care, ayushman, services, free, public, insurance | health and healthcare services |
| 5 | rs, 000, bengal, month, lakh, annually, crore, tmc | financial schemes and monetary promises |
| 6 | women, police, participation, reservation, children, sports | women, safety, and participation |
| 7 | manufacturing, bharat, global, employment, economic, infrastructure, tourism | manufacturing, growth, and employment |

These interpretations are not manually labeled ground truth. They are human-readable names assigned after looking at the top words.

## 10. NMF Topic Distribution by Party

The NMF topic distribution shows how often each party's paragraphs are assigned to each NMF topic.

| Party | Topic 0 | Topic 1 | Topic 2 | Topic 3 | Topic 4 | Topic 5 | Topic 6 | Topic 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BJP | 36 | 1 | 5 | 12 | 31 | 4 | 13 | 106 |
| CPI(M) | 97 | 10 | 27 | 29 | 12 | 5 | 13 | 15 |
| Congress | 76 | 28 | 14 | 33 | 6 | 5 | 27 | 19 |
| TMC | 39 | 40 | 9 | 23 | 16 | 44 | 9 | 28 |

![NMF topic distribution by party](outputs/figures/nmf_topics_by_party.png)

The strongest pattern is that BJP has many paragraphs in Topic 7, which is associated with manufacturing, growth, employment, infrastructure, and tourism. CPI(M) and Congress have many paragraphs in Topic 0, which includes public services, water, state, and infrastructure-related language. TMC has a relatively strong presence in Topic 5, which contains monetary terms such as `rs`, `lakh`, `crore`, and `month`, along with Bengal-specific terms.

## 11. Topic Evaluation

The project also includes a separate topic evaluation script:

```text
src/05_evaluate_topics.py
```

This script evaluates LDA and NMF using 10 topics. It uses three metrics:

| Metric | Meaning |
| --- | --- |
| Topic diversity | Checks whether topic top words are different from each other |
| Mean NPMI | Checks whether topic words tend to appear together in the same documents |
| Stability | Checks whether topics stay similar when the model is run with different random seeds |

Higher values are better for all three metrics.

Topic evaluation results:

| Method | Topics | Topic Diversity | Mean NPMI | Stability |
| --- | ---: | ---: | ---: | ---: |
| LDA | 10 | 0.580 | 0.058 | 0.315 |
| NMF | 10 | 0.940 | 0.260 | 0.843 |

NMF performs better than LDA on all three evaluation metrics in this project. NMF has higher topic diversity, higher mean NPMI coherence, and much higher stability. This suggests that NMF produces topics that are more distinct, more coherent, and more consistent across different random seeds for this manifesto corpus.

## 12. Discussion

The project results suggest that simple text-mining methods can reveal meaningful differences in manifesto language.

The sentiment analysis shows that most manifesto paragraphs are positive or neutral. This makes sense because manifestos are usually written to present plans, promises, and achievements in a positive way. The differences between parties should be interpreted carefully because the sentiment lexicon is small and manually created.

The weak policy labels show that broad general policy language, economy, governance, employment, and education are common themes. The `general` label is large because many manifesto paragraphs combine several ideas or do not match the keyword lists strongly enough.

The topic modeling results show that NMF is more suitable than LDA for this dataset. The NMF topics are easier to interpret, repeat fewer top words, and are more stable. The NPMI result also supports this because NMF's topic words co-occur more strongly than LDA's topic words.

## 13. Limitations

This project has important limitations:

1. The sentiment method uses a small manually written word list.
2. The sentiment score does not understand context, negation, sarcasm, or political framing.
3. The policy labels are weak keyword labels, not expert-verified labels.
4. PDF extraction can create imperfect text.
5. The dataset includes only four parties.
6. The dataset includes only one election year.
7. Topic names are interpreted manually from top words.
8. Topic models can change if preprocessing choices, topic counts, or random seeds are changed.

## 14. Future Improvements

The project can be improved in several ways:

1. Use a larger sentiment lexicon designed for political text.
2. Add manual annotation for a small sample of paragraphs.
3. Compare results across multiple election years.
4. Add more political parties and regional manifestos.
5. Use transformer embeddings for semantic topic modeling.
6. Try BERTopic or sentence-transformer clustering.
7. Build an interactive dashboard for exploring parties, topics, and sentiment.
8. Improve policy labels using supervised classification.

## 15. Conclusion

This project built a complete text-mining pipeline for Indian election manifestos. It started from PDF files, extracted and cleaned text, created a paragraph-level dataset, assigned weak policy labels, performed sentiment analysis, and compared topic modeling methods.

The balanced dataset contains 832 manifesto paragraphs, with 208 paragraphs from each party. The sentiment analysis found that most paragraphs are positive or neutral, with BJP having the highest average sentiment score under the simple lexicon-based method. The topic modeling analysis found that NMF performed better than LDA. NMF had higher topic diversity, higher NPMI coherence, and higher stability.

Overall, the project shows how basic NLP methods can be used to study political documents in a transparent and reproducible way.

## 16. Reference

Liu, B. (2020). Sentiment Analysis: Mining Opinions, Sentiments, and Emotions. Cambridge University Press.

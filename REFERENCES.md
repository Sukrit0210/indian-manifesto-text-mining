# References and method notes

This project studies the English-language 2024 Lok Sabha manifestos of BJP, Congress, CPI(M) and TMC. The four documents supply the observations. The sources below explain the methods and their limits.

## Sentiment and opinion mining

**Liu, B. (2020). [Sentiment Analysis: Mining Opinions, Sentiments, and Emotions](https://doi.org/10.1017/9781108639286) (2nd ed.). Cambridge University Press.**

Liu distinguishes the target of an opinion from the attitude expressed toward it. Consider “We will reduce poverty.” The term *poverty* names a problem while *reduce* describes the proposed action. A word count alone misses that relationship.

**Young, L., & Soroka, S. (2012). [Affective News: The Automated Coding of Sentiment in Political Texts](https://doi.org/10.1080/10584609.2012.671234). Political Communication, 29(2), 205–231.**

This paper describes the development and evaluation of a sentiment dictionary for political communication. It motivates comparing the pilot with an independently developed dictionary. Its validation does not establish accuracy on Indian manifestos.

**Young, L., & Soroka, S. [Lexicoder Sentiment Dictionary](https://www.snsoroka.com/data-lexicoder), August 2015 release.**

The [Python reader](src/lexicoder.py) downloads and verifies the authors' archive. It reads the base and negation dictionaries, gives priority to longer phrases and counts a matched span once. Negated positive matches contribute to the negative count and vice versa. The Python rules for punctuation and contractions are local adaptations. They do not reproduce every exception in the authors' preprocessing scripts. See the [dictionary documentation and non-commercial academic use terms](https://quanteda.io/reference/data_dictionary_LSD2015.html). The archive stays in the local raw-data folder.

### Why 43 words?

The [original list](src/02_sentiment_analysis.py) contains 22 positive and 21 negative terms selected by the project author as a transparent pilot. It includes words associated with desirable outcomes and public problems. The count of 43 reflects that selection. It has no theoretical optimum. Neither Liu nor Lexicoder supplied the list.

Both dictionaries use the pilot's score `(positive − negative) / (positive + negative + 1)`. Scores above 0.05 are positive, scores below −0.05 are negative and the remaining scores are neutral. The thresholds and smoothing constant are project choices. Neutral labels can arise from zero matches or from offsetting matches. The passage-level counts distinguish these cases.

The separate issue-word check excludes only *poverty* and *unemployment* from the negative count. Other issue terms remain, so a stable result would give limited evidence about the broader problem of confusing topic with tone.

## Text representation and topic models

- **Manning, C. D., Raghavan, P., & Schütze, H. (2008). [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/html/htmledition/tf-idf-weighting-1.html). Cambridge University Press.** TF–IDF gives more weight to terms that distinguish a passage from the collection. Counts and TF–IDF share a vocabulary within each training sample and preprocessing condition.
- **Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). [Latent Dirichlet Allocation](https://www.jmlr.org/papers/v3/blei03a.html). Journal of Machine Learning Research, 3, 993–1022.** LDA models passages as mixtures of topics and topics as distributions over words. This project uses word counts.
- **Lee, D. D., & Seung, H. S. (1999). [Learning the parts of objects by non-negative matrix factorization](https://www.nature.com/articles/44565). Nature, 401, 788–791.** NMF approximates the passage–term matrix using non-negative passage–topic and topic–term weights. Comparing both algorithms on counts holds the representation fixed. Comparing NMF on counts and TF–IDF isolates the effect of weighting within NMF.
- **Denny, M. J., & Spirling, A. (2018). [Text Preprocessing for Unsupervised Learning: Why It Matters, When It Misleads, and What to Do About It](https://doi.org/10.1017/pan.2017.44). Political Analysis, 26(2), 168–189.** Preprocessing decisions can change political text analysis. The two runs use identical paragraph partitions and random seeds. The [name list](src/topic_models.py) is specific to this project.

### How to interpret the name filter

The filtered version removes explicit party identifiers and state names from a temporary copy of the topic-model input. It preserves the original passages, sentiment inputs and party metadata. Multiword names are matched as phrases so that *west* remains available outside *West Bengal*. Ambiguous terms such as *Congress* and *Bengal* can also carry substantive meaning.

Compare top words, held-out coherence, coverage, stability and party association together. Lower party association can reflect loss of real regional priorities as well as removal of author clues. Topic numbers are local to each fit. Topic 1 in one run can describe a different issue in another.

## Evaluation

| Source | How it informs the project |
| --- | --- |
| Cohen, J. (1960). [A Coefficient of Agreement for Nominal Scales](https://doi.org/10.1177/001316446002000104). | Cohen's κ adjusts label agreement for agreement expected from the two sets of label frequencies. Neither dictionary serves as ground truth. |
| Spearman, C. (1904). [The Proof and Measurement of Association between Two Things](https://doi.org/10.2307/1412159). | Rank correlation compares passage scores and the ordering of the four party means. The four-party comparison is descriptive. |
| Bouma, G. (2009). [Normalized (Pointwise) Mutual Information in Collocation Extraction](https://svn.spraakdata.gu.se/repos/gerlof/pub/www/Docs/npmi-pfd.pdf). | NPMI measures how strongly two words co-occur. The unit is a paragraph. Two observed words with no joint occurrence receive −1. Pairs with an absent word or an undefined denominator are excluded and coverage is reported. |
| Lau, J. H., Newman, D., & Baldwin, T. (2014). [Machine Reading Tea Leaves: Automatically Evaluating Topic Coherence and Topic Model Quality](https://aclanthology.org/E14-1056/). | Held-out coherence summarizes associations among a topic's leading words in reserved passages. Human interpretability remains an open question. |
| Dieng, A. B., Ruiz, F. J. R., & Blei, D. M. (2020). [Topic Modeling in Embedding Spaces](https://aclanthology.org/2020.tacl-1.29/). | The project adapts topic diversity to the fraction of distinct terms across all top-ten word positions. Redundancy is the mean pairwise Jaccard overlap within a run. |
| Greene, D., O’Callaghan, D., & Cunningham, P. (2014). [How Many Topics? Stability Analysis for Topic Models](https://arxiv.org/abs/1404.4606). | The project measures stability across seeds. It matches topic word sets one-to-one by maximizing total Jaccard similarity with [SciPy's assignment solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html). This is a project-specific adaptation. |
| Vinh, N. X., Epps, J., & Bailey, J. (2010). [Information Theoretic Measures for Clusterings Comparison](https://www.jmlr.org/papers/v11/vinh10a.html). | Adjusted mutual information (AMI) measures the association between the dominant training topic and party, allowing for chance agreement. Unassigned passages are counted separately. |

## Scope of the experiment

The [eight-topic illustration](src/03_topic_modeling.py) uses all balanced passages. The [evaluation](src/05_evaluate_topics.py) fits the vocabulary and models only on the training portion of each sample. The balanced held-out passages provide a common comparison set for both training samples. The full sample also has additional held-out passages.

The design uses two samples, two preprocessing choices, three model and representation combinations, four topic counts and five seeds. Standard deviations describe variation across seeds or the ten dependent seed pairs. They do not give confidence intervals for future elections. Training and held-out paragraphs come from the same four manifestos, so the experiment cannot establish transfer to a new party or election.

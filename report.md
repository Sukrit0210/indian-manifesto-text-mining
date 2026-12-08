# Text Mining Indian Election Manifestos

**Sentiment and topic analysis of four English-language manifestos from the 2024 Lok Sabha election**

[Project guide](README.md) · [References and method notes](REFERENCES.md) · [Experiment tables](outputs/experiments/)

## 1. Summary

Two sentiment dictionaries gave the same ordering of party means but assigned different labels to **434 of 832 passages**. Most disagreements came from passages where the smaller dictionary found no sentiment words. Even the agreement in party ordering needs qualification. The Lexicoder means for CPI(M) and Congress differed by less than 0.001.

The topic experiments also gave different answers depending on the measure. NMF with TF–IDF consistently produced the most distinct top words. NMF with counts was the most stable on average. LDA with counts had the highest mean held-out coherence in eight of 16 matched settings. Removing party and state names usually weakened the link between topic and party, but also reduced held-out coherence.

The clearest lesson is that an aggregate result can survive a change of method even when the underlying passage labels change substantially.

## 2. Research questions

1. How do the parties compare on average sentiment, and how often do the two dictionaries agree on individual passages?
2. How sensitive are negative labels to words that name social or economic problems?
3. Which themes appear in the manifestos, and how are passages distributed across parties?
4. How do topic diversity, coherence and stability change with the algorithm, word weighting, sample size, number of topics and removal of names?

## 3. From four PDFs to two samples

The source documents are the 2024 English manifestos of the Bharatiya Janata Party (BJP), Indian National Congress (Congress), Communist Party of India (Marxist) (CPI(M)) and All India Trinamool Congress (TMC). The [extraction script](src/01_build_dataset.py) starts at a specified PDF page in each document to skip introductory material.

| Party | First PDF page | Retained passages | Balanced passages | Mean words per balanced passage |
| --- | ---: | ---: | ---: | ---: |
| BJP | 14 | 262 | 208 | 55.5 |
| Congress | 7 | 247 | 208 | 54.4 |
| CPI(M) | 22 | 208 | 208 | 50.2 |
| TMC | 11 | 251 | 208 | 70.2 |
| **Total** | | **968** | **832** | **57.6** |

The script extracts text with pypdf, normalizes punctuation and currency symbols, removes common headers and page numbers, then joins lines within each page. It closes a passage at sentence-ending punctuation after at least 35 words, at a line boundary once it reaches 130 words, or at the end of the page. It retains passages of 25–180 counted words, filters obvious extraction errors and removes exact text duplicates within each party.

A row is therefore a **paragraph-like passage**. It may combine several claims or contain only part of one. The passage ID and PDF page allow readers to inspect the source. The [full sample](data/processed/manifestos_full.csv) contains 55,314 counted words. The [balanced sample](data/processed/manifestos_balanced.csv) contains 47,907, with lengths from 25 to 143 words.

Sampling with seed 42 gives each party as many passages as the smallest collection, CPI(M). Equal passage counts still leave differences in length. For example, the average TMC passage is about 20 words longer than the average CPI(M) passage. Longer passages give dictionaries more opportunities to find matches.

![Passage counts and length distributions in the full and balanced samples](outputs/figures/sample_comparison.png)

## 4. Sentiment measurement

The [sentiment script](src/02_sentiment_analysis.py) scores the same 832 balanced passages twice.

- **Original 43.** The pilot uses 22 positive and 21 negative terms selected by the project author. It counts exact lowercase word matches, including repeated occurrences. The size of the list was a design choice.
- **LSD2015.** The [Lexicoder reader](src/lexicoder.py) uses Young and Soroka's August 2015 dictionary and negation entries. It supports prefix patterns, prioritizes longer phrases and counts a matched span once. The Python handling of punctuation and negation is a local adaptation.

For positive and negative counts P and N, both methods use the pilot's formula.

```text
score = (P − N) / (P + N + 1)
```

Scores above 0.05 are positive and scores below −0.05 are negative. All other scores are neutral. A passage with no matches gets zero. The comparison changes both the vocabulary and matching rules while holding the scoring rule fixed. [REFERENCES.md](REFERENCES.md) explains the connection to Bing Liu's work on opinion targets and Young and Soroka's work on political text.

### 4.1 Party means and label counts

| Party | Original mean | LSD2015 mean | Original − / neutral / + | LSD2015 − / neutral / + | Agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| BJP | 0.4020 | 0.6422 | 3 / 67 / 138 | 7 / 7 / 194 | 66.3% |
| TMC | 0.2336 | 0.4671 | 9 / 105 / 94 | 27 / 13 / 168 | 44.2% |
| CPI(M) | 0.1706 | 0.3049 | 13 / 116 / 79 | 37 / 29 / 142 | 40.9% |
| Congress | 0.1356 | 0.3040 | 16 / 120 / 72 | 41 / 24 / 143 | 39.9% |
| **All passages** | **0.2354** | **0.4295** | **41 / 408 / 383** | **112 / 73 / 647** | **47.8%** |

Both methods place BJP first and TMC second by mean passage score. The rank correlation across four party means is 1.000. The LSD2015 difference between CPI(M) and Congress is only **0.00085** before rounding. Their order is too close to support a strong political interpretation.

The passage scores have a much weaker Spearman correlation of **0.315**. Cohen's κ for the three labels is **0.119**. These measures answer different questions. Spearman correlation compares relative score order, while κ measures agreement on labels after accounting for the label frequencies.

[Party means](outputs/sentiment_party_comparison.csv) · [Agreement statistics](outputs/sentiment_agreement.csv) · [Passage scores](outputs/sentiment_comparison.csv)

### 4.2 Why the labels differ

| Original label ↓ / LSD2015 → | Negative | Neutral | Positive | Total |
| --- | ---: | ---: | ---: | ---: |
| Negative | 20 | 7 | 14 | 41 |
| Neutral | 63 | 45 | 300 | 408 |
| Positive | 29 | 21 | 333 | 383 |
| **Total** | **112** | **73** | **647** | **832** |

The diagonal contains 398 agreements. The largest disagreement is the **300 passages** classified as neutral by the original list and positive by LSD2015. The methods also assign opposite polarities in 43 cases.

![Party means and passage-level agreement between the dictionaries](outputs/figures/dictionary_comparison.png)

| Coverage measure | Original 43 | LSD2015 |
| --- | ---: | ---: |
| Passages with at least one match | 446 of 832 (53.6%) | 818 of 832 (98.3%) |
| Unique word forms covered | 39 of 6,206 (0.63%) | 1,198 of 6,206 (19.30%) |
| Passages with no match | 386 | 14 |

Of the 386 passages with no pilot match, LSD2015 classified 288 as positive, 58 as negative and 40 as neutral. The first two groups account for **346 of 434 disagreements (79.7%)**. When the pilot found at least one match, the methods agreed on 358 of 446 passages (80.3%). That subset is selected by the pilot vocabulary, so its higher agreement cannot establish accuracy.

[Coverage](outputs/sentiment_coverage.csv) · [Label table](outputs/sentiment_confusion.csv) · [Disagreement examples](outputs/sentiment_disagreements.csv)

### 4.3 Can a problem word determine the label?

In passage `congress_0039` on PDF page 12, Congress cites unemployment while proposing relief on student loans. The pilot finds one negative term, *unemployment*, and no positive terms. It scores the passage **−0.50**. LSD2015 records four positive matches and no negative matches, giving **+0.80**. Excluding *unemployment* from the pilot changes its score to **0.00**. The passage contains both a diagnosis and a proposed remedy, which makes a single polarity label difficult to interpret.

The [issue-word audit](outputs/issue_word_audit.csv) excludes only *poverty* and *unemployment* from the original negative count. All other terms and thresholds stay fixed.

| Party | Occurrences removed | Labels changed | Negative before | Negative after |
| --- | ---: | ---: | ---: | ---: |
| BJP | 1 | 0 | 3 | 3 |
| Congress | 10 | 6 | 16 | 11 |
| CPI(M) | 4 | 4 | 13 | 9 |
| TMC | 3 | 2 | 9 | 7 |
| **Total** | **18** | **12** | **41** | **30** |

The two terms appeared in 15 passages. Eleven negative labels became neutral and one neutral label became positive. Only 1.4% of all passages changed label, yet **26.8% of the original negative labels** disappeared. The [party ordering](outputs/issue_word_summary.csv) stayed the same. Other terms such as *inflation* and *pollution* could produce similar effects and remain untested.

### 4.4 Sentiment by keyword-based policy area

The builder assigns one area using the largest number of distinct keyword matches. It resolves ties by the order of the keyword lists and uses `general` when no keyword matches. These labels are separate from the learned topics. The table groups [balanced passage scores](outputs/sentiment_comparison.csv) by the existing `policy_area` column.

| Policy area | Passages | Original mean | LSD2015 mean |
| --- | ---: | ---: | ---: |
| General | 171 | 0.212 | 0.410 |
| Economy | 115 | 0.292 | 0.448 |
| Governance | 94 | 0.028 | 0.284 |
| Employment | 74 | 0.280 | 0.648 |
| Education | 64 | 0.269 | 0.485 |
| Infrastructure | 59 | 0.346 | 0.414 |
| Health | 54 | 0.288 | 0.522 |
| Social justice | 54 | 0.134 | 0.304 |
| Agriculture | 53 | 0.239 | 0.439 |
| Welfare | 51 | 0.366 | 0.399 |
| Climate | 43 | 0.256 | 0.403 |

The highest mean shifts from welfare under the pilot to employment under LSD2015. Governance has the lowest mean under both. Some policy keywords also appear in the original sentiment list, including *welfare* and *unemployment*. This overlap can influence the apparent differences between categories.

### 4.5 Where the two dictionaries agree and disagree

The local run produced 27 examples from the 832 balanced passages. It selected three examples from different manifestos for each of the nine possible label pairs. The export includes 9 matching labels, 12 cases where one dictionary chose neutral, and 6 cases with opposite labels. This distribution follows the sampling rule. The corpus-wide frequencies are in Section 4.2. [Full passages, PDF pages, scores and match counts](outputs/sentiment_examples.csv)

| What the passage discusses | PDF page and passage ID | Original 43 | LSD2015 |
| --- | --- | ---: | ---: |
| Improving access to public services through service centres and post offices | BJP, p. 57 · `bjp_0487` | Positive (+0.50) | Positive (+0.80) |
| Completing the remaining Eklavya Model Residential Schools | BJP, p. 35 · `bjp_0247` | Neutral (0.00) | Neutral (0.00) |
| Showcasing Indian culture through Thiruvalluvar Cultural Centres abroad | BJP, p. 39 · `bjp_0298` | Neutral (0.00) | Positive (+0.75) |
| Reviewing workplace discrimination laws and safeguarding women's rights | TMC, p. 62 · `tmc_0157` | Negative (−0.67) | Neutral (0.00) |
| Reversing the decline in defence expenditure and providing sufficient funds | Congress, p. 39 · `congress_0205` | Negative (−0.50) | Positive (+0.83) |
| Extending disability pensions, caregiver allowances and free healthcare | CPI(M), p. 53 · `cpim_0150` | Positive (+0.50) | Negative (−0.40) |

These excerpts illustrate different routes to the same label. In the Eklavya schools passage both dictionaries found zero matches, so both returned neutral. In the TMC passage, Lexicoder reached the same neutral score through two positive and two negative matches, while the original list counted *discrimination* and *inequality* as negative. The passage describes proposed protections as well as the problems they address.

The opposite labels can also be traced to the counts. In the defence passage the pilot found *decline*, while Lexicoder counted five positive and zero negative matches. In the disability pensions passage the pilot matched *free*, while Lexicoder counted one positive and three negative matches. The scores come from the full passages. The examples show how the dictionaries behave when policy proposals and problem language appear together. They do not supply a human reference label.

## 5. Which themes appear in the manifestos?

The [descriptive analysis](src/03_topic_modeling.py) fits eight topics to all 832 balanced passages with seed 42. Latent Dirichlet Allocation (LDA) uses counts. Non-negative matrix factorization (NMF) uses TF–IDF. Each passage is assigned to the topic with its largest weight. These assignments simplify passages that cover more than one issue.

| Model | Name filter | Diversity | In-sample NPMI | Party association (AMI) |
| --- | --- | ---: | ---: | ---: |
| LDA with counts | Off | 0.6625 | 0.082 | 0.037 |
| LDA with counts | On | 0.5625 | 0.055 | 0.026 |
| NMF with TF–IDF | Off | 0.9250 | 0.213 | 0.117 |
| NMF with TF–IDF | On | 0.9500 | 0.188 | 0.100 |

The [original NMF topics](outputs/topics.csv) include *congress* in topic 0, *bjp* and *bengal* in topic 1, and *bengal* and *tmc* in topic 5. These terms can identify a document as well as a policy issue. The second version removes the listed names from a temporary copy of the topic text. Sentiment scores and source passages stay unchanged.

![Original eight-topic NMF assignments by party, before name filtering](outputs/figures/nmf_topics_by_party.png)

### 5.1 What remains after filtering names?

The table combines the [filtered top words](outputs/topics_filtered.csv) with [dominant topic counts](outputs/documents_with_topics_filtered.csv). Theme names are interpretations of the word lists. Topic IDs are local to this fit and can change when the model is refitted.

| Filtered NMF topic | Selected leading words | BJP | Congress | CPI(M) | TMC |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 · Public institutions | act, public, state, government, private | 15 | 65 | 84 | 28 |
| 1 · Manufacturing and jobs | manufacturing, bharat, global, employment, hub | 79 | 20 | 14 | 27 |
| 2 · Public spending and amounts | rs, government, union, crore, lakh | 4 | 14 | 5 | 58 |
| 3 · Education and access | education, students, higher, sc, scholarships | 11 | 31 | 26 | 27 |
| 4 · Health services | health, healthcare, care, ayushman, insurance | 25 | 6 | 14 | 16 |
| 5 · Women and participation | women, police, participation, reservation, children | 9 | 23 | 12 | 12 |
| 6 · Labour and social security | workers, security, wages, migrant, social | 4 | 20 | 30 | 11 |
| 7 · Water and urban development | water, urban, cities, infrastructure, housing | 61 | 29 | 23 | 29 |
| **Total** | | **208** | **208** | **208** | **208** |

Manufacturing and employment form the largest group for BJP (79 passages). Public institutions form the largest group for Congress (65) and CPI(M) (84). For TMC, 58 passages fall into a group dominated by monetary amounts and government references. That cluster may partly reflect how schemes are described. A monetary unit alone cannot distinguish a health payment from an education grant.

## 6. How the topic models were evaluated

The [evaluation script](src/05_evaluate_topics.py) fits separate models on training passages. It holds the paragraph split fixed across all model choices. The descriptive fits in Section 5 are excluded from the 240 evaluation runs.

| Sample | Training | Held out | Shared evaluation set |
| --- | ---: | ---: | ---: |
| Balanced | 665 | 167 | 167 |
| Full | 774 | 194 | 167 |

The balanced sample is split by party with seed 42. The full experiment keeps those assignments and adds 109 training and 27 held-out passages. The shared 167 passages allow a direct comparison when the training sample changes. Across the [saved split](outputs/experiments/paragraph_split.csv), no exact passage text appeared on both sides. Each party contributes passages to both sides.

### 6.1 Experimental design

| Choice | Values |
| --- | --- |
| Sample | Balanced, full |
| Preprocessing | Standard English stop words, then a separate version also excluding listed party and state names |
| Model and input | LDA with counts, NMF with counts, NMF with TF–IDF |
| Number of topics | 5, 8, 10, 15 |
| Random seeds | 1, 7, 21, 42, 99 |

The design gives **48 configurations × 5 seeds = 240 fits**. Comparing LDA and NMF with counts holds the representation fixed. Comparing both versions of NMF shows how term weighting changes the results. Each training partition supplies its own vocabulary and TF–IDF weights. The vectorizer excludes terms found in more than 90% of training passages.

The [model code](src/topic_models.py) sets the iteration limit to 50 for LDA and 2,000 for NMF. NMF uses NNDSVDa initialization. The saved files contain all expected scores, but omit iteration counts and convergence flags. Completion alone cannot establish that every fit converged.

### 6.2 What the scores measure

| Measure | Interpretation |
| --- | --- |
| Held-out NPMI | How often a topic's ten leading words occur together in reserved passages, relative to their individual frequencies |
| Pair coverage | Fraction of the 45 word pairs per topic for which NPMI is defined |
| Diversity | Fraction of distinct words across all top-ten positions in a fit |
| Redundancy | Mean Jaccard overlap of top-word sets within a fit. Lower values indicate less repetition |
| Stability | Mean one-to-one matched Jaccard similarity across the ten pairs of seeds per configuration |
| Party AMI | Adjusted mutual information between dominant training topic and party. A higher value means assignments are more closely associated with party identity |

Coherence first averages valid word-pair scores within each topic, then averages the topic means. If two individually observed words never occur together, the pair receives −1. A pair is excluded if either word is absent or the normalization is undefined. Coverage therefore belongs alongside coherence.

## 7. Results across 240 fits

### 7.1 The preferred model depends on the metric

Each row averages 16 configurations for one model, giving equal weight to each sample, filtering choice and topic count. The stability column averages seed-pair comparisons. The [summary table](outputs/topic_evaluation.csv) gives the mean, standard deviation and count for every configuration.

| Model | Train NPMI | Held-out NPMI | Pair coverage | Diversity | Redundancy | Stability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LDA with counts | 0.015 | −0.182 | 99.3% | 0.610 | 0.128 | 0.297 |
| NMF with counts | 0.157 | −0.193 | 94.2% | 0.861 | 0.024 | 0.955 |
| NMF with TF–IDF | 0.206 | −0.209 | 95.2% | 0.944 | 0.008 | 0.883 |

NMF with TF–IDF led on diversity in every matched setting. NMF with counts was more stable than LDA in all 16 settings. Yet on held-out coherence, LDA led in eight settings and each NMF version led in four. The large difference between training and held-out NPMI for TF–IDF NMF shows why relying on the original in-sample scores would change the conclusion.

### 7.2 How the number of topics matters

Each cell is the mean held-out NPMI across both samples, both preprocessing choices and five seeds.

| Topics | LDA with counts | NMF with counts | NMF with TF–IDF |
| ---: | ---: | ---: | ---: |
| 5 | −0.134 | −0.087 | −0.081 |
| 8 | −0.164 | −0.174 | −0.212 |
| 10 | −0.186 | −0.204 | −0.233 |
| 15 | −0.245 | −0.305 | −0.308 |

**Five topics gave the highest mean held-out NPMI in all 12 combinations** of model, sample and filtering choice. Five was also the smallest count tested. This identifies the strongest tested setting for coherence, leaving the performance of smaller topic counts open. Eight topics remain useful for inspecting finer themes and comparing against the pilot.

![Coherence, diversity, stability, redundancy and party association by topic count with original text](outputs/figures/topic_experiments_original.png)

### 7.3 Variation across seeds

For the balanced sample with eight topics, the table reports mean ± sample standard deviation. NPMI uses five fits. Stability uses the ten pairs of those fits.

| Model | Names filtered | Held-out NPMI | Stability |
| --- | --- | ---: | ---: |
| LDA with counts | No | −0.157 ± 0.033 | 0.284 ± 0.025 |
| LDA with counts | Yes | −0.206 ± 0.068 | 0.297 ± 0.030 |
| NMF with counts | No | −0.137 ± 0.000 | 1.000 ± 0.000 |
| NMF with counts | Yes | −0.199 ± 0.000 | 1.000 ± 0.000 |
| NMF with TF–IDF | No | −0.155 ± 0.000 | 1.000 ± 0.000 |
| NMF with TF–IDF | Yes | −0.184 ± 0.042 | 0.725 ± 0.146 |

A stability score of 1 means the matched top-ten sets were identical across seeds. Word order and weights can still differ. NNDSVDa initialization can produce very similar starting points. The ten seed pairs reuse the same fits, so their standard deviation describes variation within this experiment.

### 7.4 Why can coherence be negative?

All 48 configuration means were negative on held-out passages. Consider the eight-topic TF–IDF NMF fit on the original balanced training set with seed 42. Its [saved topic words](outputs/experiments/topic_words.csv) give 8 × 45 = 360 within-topic pair positions. All were scorable in both partitions.

| Reference passages | Pairs never observed together | NPMI |
| --- | ---: | ---: |
| 665 training passages | 19 of 360 | 0.234 |
| 167 held-out passages | 140 of 360 | −0.155 |

Each of those 140 pairs received −1 on held-out text even though both terms appeared individually. The small evaluation sample gives rare pairs fewer opportunities to occur. The model also learned its top words on the training passages. This comparison cannot separate the effects of sample size and fitting. A negative NPMI value describes co-occurrence and has no sentiment interpretation.

### 7.5 Does using every retained passage help?

On the **same 167 held-out passages**, the full training sample improved mean NPMI in seven of eight settings for LDA, four of eight for count NMF and one of eight for TF–IDF NMF. The average changes were +0.019, +0.016 and −0.038 respectively. The extra 109 training passages change both sample size and party composition, so the comparison cannot isolate a pure size effect.

[Individual fits](outputs/experiments/topic_runs.csv) · [Seed-pair stability](outputs/experiments/topic_stability.csv)

## 8. What changes when names are removed?

The [120 paired comparisons](outputs/experiments/filtered_minus_original.csv) hold the sample, model, topic count and seed fixed. Each change is the filtered value minus its original counterpart. The comparison uses the same passages on both sides.

| Model | Lower party AMI | Mean change in AMI | Lower held-out NPMI | Mean change in NPMI |
| --- | ---: | ---: | ---: | ---: |
| LDA with counts | 21/40 | −0.0030 | 34/40 | −0.0717 |
| NMF with counts | 38/40 | −0.0337 | 40/40 | −0.0607 |
| NMF with TF–IDF | 32/40 | −0.0165 | 35/40 | −0.0300 |
| **All paired fits** | **91/120** | **−0.0177** | **109/120** | **−0.0541** |

Both measures fell together in **87 of 120 pairs**. Across all models, mean diversity increased from 0.796 to 0.814. Filtering made explicit author clues less visible, but also removed some words that regularly appeared together.

![Change in party association and held-out coherence after filtering names](outputs/figures/name_filter_effect.png)

A lower AMI can arise because the model loses a party name, a regional priority or both. For example, *Bengal* can identify a manifesto and specify where a proposal applies. The filtered version is useful for examining policy vocabulary. Keeping the original version makes the cost of filtering visible.

[All results with names filtered](outputs/figures/topic_experiments_filtered.png) · [Original topic words](outputs/topics.csv) · [Filtered topic words](outputs/topics_filtered.csv)

## 9. Limitations and next steps

1. **Four documents, one election.** The holdout tests new passages from familiar documents. Testing transfer requires other elections or parties. Party and document identity coincide here.
2. **No independent sentiment labels.** Agreement, coverage and score correlations cannot establish classification accuracy. A future annotation study could distinguish criticism of a current condition from support for a proposed remedy.
3. **Extraction and sampling.** Starting pages, line breaks, length limits and one balanced draw affect the corpus. Repeating the sampling and splitting across additional seeds would show how much the results depend on the selected passages.
4. **Topic interpretation.** Coherence, stability and diversity describe different properties. A reproducible topic may still reflect writing style, and a rare but useful theme may have low held-out coherence. The selected topic counts share the same evaluation passages. A new independent sample would be needed to confirm a choice made here.
5. **Run diagnostics.** A future run should record the number of iterations and convergence status for each NMF fit. The current files cannot establish whether the higher iteration limit resolved every earlier warning.

## 10. Conclusion

The original dictionary and LSD2015 tell a similar story at the level of party means. At passage level, their disagreement is substantial and concentrated where the original list has no matches. The ranking also changes when the analysis moves from parties to policy areas. Reporting coverage alongside the scores makes these differences visible.

For topic exploration, TF–IDF NMF offers the widest range of distinct leading words, while count NMF gives the most consistent word sets across seeds on average. For held-out coherence, the strongest recurring finding concerns the number of topics. Five outperformed the larger counts in every model, sample and preprocessing combination tested. The eight-topic example remains useful for showing how labour, education, health, manufacturing and public spending appear across the four documents.

Removing names reduces one source of party identification, but can also discard regional information and weaken word co-occurrence. Reporting both versions gives readers a way to judge which findings survive that choice.

## Sources and reproducibility

The [references and method notes](REFERENCES.md) link each measure to its theoretical source, including Bing Liu (2020), Young and Soroka (2012), Blei, Ng and Jordan (2003), and Lee and Seung (1999). The [README](README.md) lists the PDF filenames, dependencies and commands needed to reproduce the analysis.

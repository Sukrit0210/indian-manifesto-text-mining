# Text Mining Indian Election Manifestos

How much does the choice of text analysis method change what we conclude about an election manifesto? This project compares sentiment dictionaries and topic models on English-language manifestos from the **2024 Indian general election**.

[Read the report](report.md) · [References and method notes](REFERENCES.md) · [Browse the results](outputs/)

## Main findings

- **Same party ranking, different passage labels.** The original 43-word list and the Lexicoder Sentiment Dictionary (LSD2015) ranked the parties in the same order by mean score. They agreed on just **398 of 832 passages (47.8%)**. The two lowest Lexicoder means were less than 0.001 apart.
- **Coverage explains much of the difference.** In 346 of the 434 disagreements, the original list matched no words. The pilot labels these passages neutral by default.
- **The choice of topic model depends on the question.** NMF with TF–IDF produced the most diverse top words in all 16 matched settings. NMF with counts had the highest average stability. LDA had the highest held-out coherence in 8 of the 16 settings.
- **Removing names involves a trade-off.** Filtering party and state names reduced the association between party and topic in 91 of 120 paired runs. Held-out word coherence also fell in 109 pairs.

These are comparisons of automated measurements. Without independent human labels, the results cannot establish which dictionary is more accurate.

## Dataset

The [dataset builder](src/01_build_dataset.py) extracts paragraph-like passages from four PDFs, removes noisy text and exact duplicates within each party, and samples 208 passages per party with seed 42.

| Party | Full sample | Balanced sample | First PDF page used |
| --- | ---: | ---: | ---: |
| BJP | 262 | 208 | 14 |
| Congress | 247 | 208 | 7 |
| CPI(M) | 208 | 208 | 22 |
| TMC | 251 | 208 | 11 |
| **Total** | **968** | **832** | |

Each row contains a passage ID, party, election year, PDF page, keyword-based policy area, word count and text. The [full sample](data/processed/manifestos_full.csv) contains all retained passages. The [balanced sample](data/processed/manifestos_balanced.csv) is a subset of it. Sentiment uses the balanced sample. Topic experiments use both.

## Sentiment analysis

The two dictionaries use the same formula, `(positive − negative) / (positive + negative + 1)`. Each party mean gives equal weight to its 208 passages.

| Party | Original 43 | LSD2015 | Label agreement |
| --- | ---: | ---: | ---: |
| BJP | 0.4020 | 0.6422 | 66.3% |
| TMC | 0.2336 | 0.4671 | 44.2% |
| CPI(M) | 0.1706 | 0.3049 | 40.9% |
| Congress | 0.1356 | 0.3040 | 39.9% |

![Mean sentiment by party and the number of passages assigned each pair of labels](outputs/figures/dictionary_comparison.png)

A separate sensitivity check removes *poverty* and *unemployment* from the pilot's negative list. Twelve labels change, including 11 of the 41 originally negative passages. The original 43-word list remains available for comparison.

## Topic modeling

The descriptive analysis fits eight topics to all 832 balanced passages. The separate evaluation uses **240 fits** across two samples, two name-filtering choices, three model configurations, four topic counts (5, 8, 10, 15) and five seeds. Each model learns its vocabulary from training passages only.

| Model | Mean held-out NPMI | Mean diversity | Mean stability |
| --- | ---: | ---: | ---: |
| LDA with counts | −0.182 | 0.610 | 0.297 |
| NMF with counts | −0.193 | 0.861 | 0.955 |
| NMF with TF–IDF | −0.209 | 0.944 | 0.883 |

Each row averages 16 settings equally. NPMI measures how often a topic's leading words occur together in reserved passages. Diversity measures how many top words are unique. Stability measures how similar matched topics remain across seeds. Five topics gave the highest mean held-out NPMI for every model, sample and filtering combination tested. The [report](report.md) explains why the held-out scores are negative and how to interpret the eight-topic example.

![Paired changes in party association and held-out coherence after removing names](outputs/figures/name_filter_effect.png)

## Reproduce the analysis

Use Python 3.14 and a CPU. No GPU is required. Open the project folder in VS Code and select a Python interpreter.

1. Place the four English PDFs in `data/raw/` using the exact filenames below. The repository excludes the raw files. Use the same editions because extraction relies on PDF page numbers.
2. Close any output CSVs open in Excel. A full run replaces the generated tables and plots.
3. Open [run_all.py](run_all.py) and click **Run Python File**, or run the PowerShell commands below from the repository root.

```text
data/raw/BJP 2024.pdf
data/raw/Congress 2024.pdf
data/raw/CPIM 2024.pdf
data/raw/TMC 2024.pdf
```

```powershell
py -3.14 -m pip install -r requirements.txt
py -3.14 run_all.py
```

The runner checks for missing packages. On first use, the sentiment script downloads the [official LSD2015 archive](https://www.snsoroka.com/data-lexicoder), verifies its checksum and caches it in `data/raw/`. Internet access is required for that download. The dictionary is for non-commercial academic use. See [REFERENCES.md](REFERENCES.md) for attribution, usage terms and details of the Python adaptation.

If both processed CSVs are already available, you can skip PDF extraction and run stages 2–6 in order from the repository root.

```powershell
py -3.14 src/02_sentiment_analysis.py
py -3.14 src/03_topic_modeling.py
py -3.14 src/04_make_plots.py
py -3.14 src/05_evaluate_topics.py
py -3.14 src/06_experiment_plots.py
```

## Files to inspect

| Question | Results |
| --- | --- |
| Which passages received different labels? | [All scores](outputs/sentiment_comparison.csv) · [Disagreements](outputs/sentiment_disagreements.csv) · [Coverage](outputs/sentiment_coverage.csv) |
| How much do two issue words matter? | [Passage audit](outputs/issue_word_audit.csv) · [Party summary](outputs/issue_word_summary.csv) |
| Which words define the eight topics? | [Original](outputs/topics.csv) · [Names filtered](outputs/topics_filtered.csv) |
| Which paragraphs were held out? | [Partition by passage ID](outputs/experiments/paragraph_split.csv) |
| How do results vary across seeds? | [48 summaries](outputs/topic_evaluation.csv) · [240 fits](outputs/experiments/topic_runs.csv) · [480 seed pairs](outputs/experiments/topic_stability.csv) |
| What changes when names are removed? | [120 paired differences](outputs/experiments/filtered_minus_original.csv) · [Top words by run](outputs/experiments/topic_words.csv) |

## Scope

The study covers four English documents from a single election. Held-out passages come from the same manifestos as training passages. The findings describe these texts and do not establish how the methods would perform in a new election, language or party.

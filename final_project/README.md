# Disneyland Guest Complaints Across Three Parks

**Zero-shot detection and error-aware regression**

Tingwei Zheng, DATASCI 507 Data Science Analytics using Python, University of Michigan, final project

Star ratings summarize a visit but not what went wrong. This project detects six complaint aspects,
namely waiting, prices, food, staff, crowding, and closures or maintenance, in 42,629 English
TripAdvisor reviews of Disneyland California, Paris and Hong Kong. It compares a keyword baseline
with the Hugging Face zero-shot model
[`facebook/bart-large-mnli`](https://huggingface.co/facebook/bart-large-mnli) and estimates how each
complaint is associated with star ratings within each park. In response to the feedback on the
proposal, it also measures how classification mistakes carry into the rating regression, through a
same-review comparison, a high-confidence restriction and a prediction-powered correction.

**Report:** [`report/summary.pdf`](report/summary.pdf), IEEE conference format, 5 pages.

## Headline results

| Question | Result |
|---|---|
| Detection accuracy on 200 held-out reviews, macro F1 | On the oversampled test set the keyword rule reaches 0.72 and BART 0.70. Weighted to the review population, BART reaches 0.66 and the rule 0.56, a difference of 0.10 with a bootstrap interval from 0.03 to 0.17. The rule's precision falls to 0.44 once satisfied 4 and 5 star reviews receive their population weight. |
| Complaint rates after the prediction-powered correction | Waiting has the highest point estimate in every park: 19.5% in California, 46.5% in Paris and 22.6% in Hong Kong. Crowding is close behind in California at 18.8%. Paris has the highest corrected rate for five of the six aspects. The intervals are wide. |
| Rating association before correction | BART staff indicators carry the largest within-park drop, 0.76 stars in California, 0.99 in Paris and 0.80 in Hong Kong. |
| Effect of classification errors | On the same 200 reviews, predictions move the waiting coefficient from -0.63 to -0.28 and the closure coefficient from -0.51 to -0.06, while staff moves from -0.21 to -0.60. Keeping only high-confidence predictions shifts park-level estimates by a median of 0.12 stars but keeps confident errors. The pooled corrected estimates are -0.69 for waiting, -0.75 for closures and -0.36 for staff, whose interval includes zero. |
| Simulation check | With a true slope of -1, the uncorrected slope averages -0.83 and the corrected slope -0.996, with 95% coverage of the corrected intervals over 300 simulated populations. |
| Reviewer location | No consistent difference between reviewers whose location matches the park and the others. |
| Reference label consistency | A second blind labelling pass over 30 reserved reviews agrees on 96.7% of 180 decisions, Cohen's kappa 0.92. |

How often a complaint appears and how strongly it is linked to ratings are different questions, and
the answer to the second depends on how classification error is handled.

## Repository layout

```
final_project/
  run_pipeline.py               
  requirements.txt              
  annotation_tool.html          
  src/
    config.py                   fixed constants: aspects, hypotheses, model revision, seed
    prepare.py                  cleaning, deduplication, language screen, check of the frozen sample
    rules.py                    keyword baselines: mention, complaint cue, strict
    infer.py                    BART zero-shot scoring, windowed, cached and resumable
    evaluate.py                 development selection, held-out test, repeat-label agreement
    stats.py                    OLS with HC3, design-weighted OLS, prediction-powered OLS and mean
    analysis.py                 complaint rates, park-interacted regression, sensitivity, error analysis
    diagnostics.py              bf16 check, simulation of the correction, keyword-rule errors, label checks
    rating_baseline.py          TF-IDF rating classifier from the proposal
    figures.py                  figures for the report, PDF and PNG, in one shared style
    report_values.py            writes every result quoted in the report to report/values.tex
  tests/test_pipeline.py        
  data/
    annotation_manifest.csv     
    annotation_blind_ids.csv    
    reference_labels_llm.csv    
    repeat_labels_llm.csv       
  results/                      
  report/                       
  docs/                         
```


## Reproduce

```bash
cd final_project
python -m venv .venv && source .venv/bin/activate     # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py            # reuses the cached BART scores in results/
python run_pipeline.py --latex    # rebuilds report/summary.pdf with pdflatex
```

* **Data.** `src/prepare.py` downloads a public mirror of Arush Chillar's Kaggle
  [Disneyland Reviews](https://www.kaggle.com/datasets/arushchillar/disneyland-reviews) dataset to
  `data/DisneylandReviews.csv`, which git ignores, and checks its SHA-256. The Kaggle CSV can also be
  placed there by hand.
* **Model.** With the cached scores in `results/`, `run_pipeline.py` does not load the model. For a
  fresh run, Transformers downloads `facebook/bart-large-mnli` at the pinned revision on first use,
  about 1.6 GB.
* **Compute.** The cached BART scores let the analysis run in minutes. Scoring again from scratch
  with `--fresh-bart` took about 2.5 hours on a two-core CPU in bfloat16. A GPU is much faster.
* **Tests.** `python -m unittest discover -s tests -v`

Steps run by `run_pipeline.py`:

| Step | Command | Main outputs |
|---|---|---|
| 1. Clean and audit | `python -m src.prepare` | `results/data_audit.csv`, `results/data_metadata.json` |
| 2. Score the labelled sample | `python -m src.infer --annotation all --wording 0` and `--wording 1` | `results/bart_annotation_w0.csv`, `results/bart_annotation_w1.csv` |
| 3. Development selection | `python -m src.evaluate freeze` | `results/dev_selection.csv`, `results/frozen_settings.json` |
| 4. Held-out test | `python -m src.evaluate test` | `results/test_metrics.csv`, bootstrap intervals, error list |
| 5. Repeat-label agreement | `python -m src.evaluate repeat` | `results/diagnostics/repeat_agreement.csv` |
| 6. Score the corpus sample | `python -m src.infer --cap 1500 --wording 0` | `results/bart_corpus_w0.csv`, 4,500 reviews |
| 7. Rating classifier from the proposal | `python -m src.rating_baseline` | `results/rating_baseline.json` |
| 8. Regressions and error analysis | `python -m src.analysis` | `prevalence.csv`, `sensitivity.csv`, `propagation.csv`, `location.csv` |
| 9. Diagnostics | `python -m src.diagnostics sanity`, `simulate`, `rulefp`, `labelcheck` | `results/diagnostics/`, including `ppi_simulation_reps.csv` |
| 10. Figures and report numbers | `python -m src.figures`, `python -m src.report_values` | `report/figures/`, `report/values.tex`, `report/tab_*.tex` |

## Method in brief

1. **Sample and labels.** 300 reviews were drawn once from nine park and rating strata, 100 for
   development and 200 for testing. The weights `N_h/n_h` give population-level metrics. The
   reference labels were assigned by Claude Opus 5.5 under `docs/ANNOTATION_GUIDELINES.md`, without
   access to ratings, parks, the split or any model output, as documented in
   `docs/LABELING_PROTOCOL.md`.
2. **Classifiers.** Three keyword rules, and BART with two hypothesis wordings and four thresholds.
   Long reviews are scored in overlapping windows and each aspect keeps its highest score.
3. **Selection.** The best configuration of each family by development macro F1 was fixed before
   testing. Test metrics are reported unweighted and weighted to the population, with stratified
   bootstrap intervals. The corpus analysis uses BART, a choice made after the test evaluation
   because the population-weighted results favor it; the keyword rule is reported alongside.
4. **Regression.** Rating on park, the six complaint indicators and their park interactions, visit
   year and location group, estimated by OLS with HC3 standard errors. The within-park association
   of an aspect is its main effect plus its park interaction.
5. **Classification errors.** A pooled model is estimated with reference and predicted labels on the
   same test reviews, with high-confidence predictions only, and with the prediction-powered
   estimator of Angelopoulos et al. (2023) and Egami et al. (2023), which adds a correction term from
   the labelled sample. A unit test and a simulation (Fig. 3b of the report) check that the
   correction is unbiased when errors depend on the rating.

## Optional human check of the reference labels

Label the 30 reserved reviews in `annotation_tool.html` with the Repeat 30 mode, export the CSV, then
run `python -m src.evaluate agreement --human human_repeat.csv` to obtain per-aspect agreement and
Cohen's kappa against the reference labels.

## Limitations

The reference labels come from one language model rather than from human annotators, so the
reported accuracy is agreement with that model and the correction targets these labels rather than
independently verified complaints. With 200 test labels the corrected estimates are imprecise.
TripAdvisor reviewers choose whether to write, the visits end in 2019, and a reported location is
not a place of residence. All regression results are associations, not causal effects.

## Use of generative AI

See [`docs/AI_USE.md`](docs/AI_USE.md). Claude (Anthropic) assisted with programming and editing and
assigned the reference labels described in Section II-B of the report. All numbers come from the
executed scripts, and all references were checked against their sources.

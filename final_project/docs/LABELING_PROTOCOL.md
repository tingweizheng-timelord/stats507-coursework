# How the reference labels were produced

The 300 sampled reviews carry six binary reference labels, one per aspect. They were assigned by a
large language model, Claude Opus 5.5 (Anthropic), following `docs/ANNOTATION_GUIDELINES.md`. This
file records the procedure so that the labels can be checked, recreated or replaced.

| Item | Detail |
|---|---|
| Annotator | Claude Opus 5.5 (Anthropic), interactive session |
| Input | Review text only, in the shuffled order of `data/annotation_blind_ids.csv` |
| Blinding | No star rating, park, split, reviewer location, BART score or rule flag was shown |
| Order | The 100 development reviews first, then the 200 test reviews |
| Instructions | `docs/ANNOTATION_GUIDELINES.md` |
| Output | `data/reference_labels_llm.csv` with review ID, split and six 0/1 labels, no review text |
| Editing | No label was changed after any model output was computed |

## Repeat labelling of the 30 reserved reviews

To measure labelling consistency, the 30 reserved reviews flagged in `data/annotation_manifest.csv`
were labelled a second time, in a new random order and without access to the
first labels. The second pass is
stored in `data/repeat_labels_llm.csv`, and `python -m src.evaluate repeat` compares the two passes
(`results/diagnostics/repeat_agreement.csv`).

| Aspect | Positives, first pass | Positives, second pass | Agreement | Cohen's kappa |
|---|---:|---:|---:|---:|
| Waiting | 12 | 13 | 96.7% | 0.93 |
| Prices | 11 | 10 | 96.7% | 0.93 |
| Food | 7 | 8 | 96.7% | 0.91 |
| Staff | 6 | 7 | 96.7% | 0.90 |
| Crowding | 5 | 5 | 100% | 1.00 |
| Closures | 10 | 10 | 93.3% | 0.85 |
| All 180 decisions | 51 | 53 | 96.7% | 0.92 |

The two passes agree on 174 of the 180 aspect decisions. This measures the consistency of the
annotator, not the correctness of its labels.

## Convergent check

`results/diagnostics/reference_label_checks.csv` compares the labels with the strict keyword rule.
When the rule finds an explicit complaint pattern, such as rude staff or an overpriced visit, the
reference label is positive in 92.7% of the 123 aspect decisions. When an aspect is never mentioned,
3% to 10% of reviews are still labelled positive, which reflects implicit complaints such as spending
ten hours in the park for five rides.

## What the labels support

* The metrics in `results/test_metrics.csv` measure agreement with these reference labels. They are
  not human-validated accuracy, and a language model may share some blind spots with an NLI model.
* The prediction-powered correction in `src/stats.py` targets the regression on the reference
  labels. If the reference labels are biased, so is the target.

## Optional human check

1. Open `annotation_tool.html` in a browser, load the raw CSV and `data/annotation_blind_ids.csv`,
   choose Repeat 30, label the 30 reserved reviews and export `human_repeat.csv`.
2. Run `python -m src.evaluate agreement --human human_repeat.csv`. This writes per-aspect agreement
   and Cohen's kappa to `results/diagnostics/human_reference_agreement.csv`.

Human labels can be shared by review ID. Review text should never be committed.

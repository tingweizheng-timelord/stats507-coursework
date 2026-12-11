"""

Reproducible diagnostics quoted in the report.

  python -m src.diagnostics sanity      # bfloat16 vs float32 BART decisions on invented examples
  python -m src.diagnostics simulate    # bias/coverage of naive vs prediction-powered OLS
  python -m src.diagnostics rulefp      # context of keyword-rule false positives on the test set
  python -m src.diagnostics labelcheck  # reference labels against the strict and mention rules

Outputs in results/diagnostics/: sanity_check.csv, ppi_simulation.json, rule_false_positives.csv,
reference_label_checks.csv

"""

import argparse
import json

import numpy as np
import pandas as pd

from .config import ASPECTS, HYPOTHESES, OUT, REFERENCE
from .stats import ppi_ols, weighted_ols

DIAG = OUT / "diagnostics"
CASES = [  # invented sentences (not dataset text): expected label in the last field
    ("wait_complaint", "The queues were awful and took three hours.", HYPOTHESES[0][0], 1),
    ("wait_praise", "There were no queues at all. We walked straight in.", HYPOTHESES[0][0], 0),
    ("staff_complaint", "The staff were exceptionally rude.", HYPOTHESES[0][3], 1),
    ("staff_praise", "The staff were friendly and patient.", HYPOTHESES[0][3], 0),
    ("price_complaint", "Twenty dollars for a sandwich is a rip-off.", HYPOTHESES[0][1], 1),
    ("closure_complaint", "Half the rides were closed for refurbishment.", HYPOTHESES[0][5], 1),
]


def sanity():
    from .infer import load_model, score_pairs
    rows = {}
    for bf16 in (False, True):
        tok, net, ent, con = load_model(bf16=bf16)
        rows["bf16" if bf16 else "fp32"] = score_pairs(tok, net, ent, con, [c[1] for c in CASES], [c[2] for c in CASES])
        del net
    d = pd.DataFrame({"case": [c[0] for c in CASES], "expected": [c[3] for c in CASES], **rows})
    d["same_decision"] = (d.fp32 >= 0.5) == (d.bf16 >= 0.5)
    DIAG.mkdir(parents=True, exist_ok=True)
    d.to_csv(DIAG / "sanity_check.csv", index=False)
    print(d.round(4).to_string(index=False), "\nmax |fp32-bf16| =", round(float((d.fp32 - d.bf16).abs().max()), 4))


def simulate(reps=300, seed=0):
    N, n_s, n_t, prev, recall, fpr_low, fpr_high = 40000, 4500, 200, 0.15, 0.7, 0.03, 0.11
    rng = np.random.default_rng(seed)
    naive, ppi, ses, cover = [], [], [], 0
    for _ in range(reps):
        z = rng.binomial(1, prev, N)
        y = 4.4 - 1.0 * z + rng.normal(0, 1, N)
        zh = np.where(z == 1, rng.binomial(1, recall, N),
                      rng.binomial(1, np.clip(0.03 + 0.08 * (y < 3.5), 0, 1)))   # 0.03, or 0.11 if y < 3.5
        X, Xh = np.c_[np.ones(N), z], np.c_[np.ones(N), zh]
        S, T = rng.choice(N, n_s, replace=False), rng.choice(N, n_t, replace=False)
        wS, vT = np.full(n_s, N / n_s), np.full(n_t, N / n_t)
        naive.append(weighted_ols(y[S], Xh[S], wS, np.zeros(n_s))[0][1])
        th, cov = ppi_ols(y[S], Xh[S], wS, np.zeros(n_s), y[T], X[T], Xh[T], vT, np.zeros(n_t), N)
        ppi.append(th[1])
        se = np.sqrt(cov[1, 1])
        ses.append(se)
        cover += th[1] - 1.96 * se < -1.0 < th[1] + 1.96 * se
    naive, ppi = np.asarray(naive), np.asarray(ppi)
    out = {"reps": reps, "true_slope": -1.0, "naive_mean": float(np.mean(naive)), "ppi_mean": float(np.mean(ppi)),
           "ppi_sd": float(np.std(ppi)), "ppi_coverage_95": cover / reps,
           "naive_sd": float(np.std(naive)),
           "naive_central95": [float(q) for q in np.quantile(naive, [0.025, 0.975])],
           "ppi_central95": [float(q) for q in np.quantile(ppi, [0.025, 0.975])],
           "design": {"population": N, "predicted": n_s, "labelled": n_t, "prevalence": prev, "recall": recall,
                      "false_positive_rate": [fpr_low, fpr_high], "low_rating_cutoff": 3.5}}
    DIAG.mkdir(parents=True, exist_ok=True)
    (DIAG / "ppi_simulation.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame({"replication": np.arange(1, reps + 1), "uncorrected": naive, "corrected": ppi,
                  "corrected_se": ses}).to_csv(DIAG / "ppi_simulation_reps.csv", index=False)
    print({k: out[k] for k in ["reps", "naive_mean", "ppi_mean", "ppi_sd", "ppi_coverage_95"]})


def rule_false_positives():
    import re
    from .prepare import read_eligible
    text = read_eligible()[["review_id", "text"]]
    e = pd.read_csv(OUT / "test_errors.csv")
    fp = e[e.family.eq("rules") & e.error.eq("false_positive")].merge(text, on="review_id")
    cue = re.compile(r"\b(no|not|never|short|quick|little|minimal|reasonabl\w*|great|good|lovely|excellent|"
                     r"delicious|friendly|helpful|nice|amazing|fantastic|fine|ok|okay|worth)\b", re.I)
    terms = {"wait": r"queue|line|wait", "food": r"food|meal|restaurant|eat|dining|snack",
             "crowd": r"crowd|busy|packed|people"}
    rows = []
    for a, t in terms.items():
        g = fp[fp.aspect.eq(a)]
        near = sum(any(cue.search(x[max(0, m.start() - 40): m.end() + 40]) for m in re.finditer(t, x))
                   for x in g.text.str.lower())
        rows.append(dict(aspect=a, false_positives=len(g), praise_or_negation_nearby=int(near)))
    m = pd.read_csv(OUT.parent / "data" / "annotation_manifest.csv")
    fp = fp.merge(m[["review_id", "stratum"]], on="review_id")
    out = pd.DataFrame(rows)
    out["share_fp_in_high_rating_strata"] = fp.stratum.str.endswith("4-5").mean()
    DIAG.mkdir(parents=True, exist_ok=True)
    out.to_csv(DIAG / "rule_false_positives.csv", index=False)
    print(out.to_string(index=False))


def label_checks():
    ref = pd.read_csv(REFERENCE)
    rules = pd.read_csv(OUT / "rule_predictions.csv")
    d = ref.merge(rules, on="review_id", validate="one_to_one")
    rows = []
    for a in ASPECTS:
        fired, absent = d[f"strict_{a}"].eq(1), d[f"mention_{a}"].eq(0)
        rows.append(dict(aspect=a, strict_fires=int(fired.sum()), ref_positive_when_fired=d.loc[fired, a].mean(),
                         ref_positive_when_no_mention=d.loc[absent, a].mean()))
    out = pd.DataFrame(rows)
    DIAG.mkdir(parents=True, exist_ok=True)
    out.to_csv(DIAG / "reference_label_checks.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["sanity", "simulate", "rulefp", "labelcheck"])
    a = p.parse_args()
    {"sanity": sanity, "simulate": simulate, "rulefp": rule_false_positives, "labelcheck": label_checks}[a.what]()

"""

Step 5: corpus analysis with the frozen classifier.

  python -m src.analysis

Outputs (results/):
  prevalence.csv          complaint prevalence by park: naive classifier vs prediction-powered
  contrasts.csv           park-specific adjusted rating differences (interacted OLS, HC3)
  sensitivity.csv         the same contrasts under other thresholds, high-confidence subsets,
                          the no-visit-year model and the lexical rules on the full corpus
  propagation.csv         pooled coefficients: reference labels vs predictions vs PPI correction
  confidence_accuracy.csv test-set accuracy of high- vs low-confidence BART predictions
  location.csv            complaint shares by reported reviewer-location group within park
  
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import ASPECTS, MANIFEST, OUT, PARKS, REFERENCE, THRESHOLDS
from .prepare import read_eligible
from .rules import predict
from .stats import ci, ols_hc3, ppi_mean, ppi_ols, weighted_ols

CONF_BANDS = {"confident_0.2": 0.2, "confident_0.1": 0.1}
MIN_CELL = 5


# data
def frozen():
    return json.loads((OUT / "frozen_settings.json").read_text())


def rule_predictions(d):
    path = OUT / "rule_predictions.csv"
    if not path.exists():
        predict(d).to_csv(path, index=False)
    return pd.read_csv(path)


def corpus_frame(scores_path=None):
    d = read_eligible().drop(columns="text")
    d = d.merge(rule_predictions(read_eligible()), on="review_id", validate="one_to_one")
    fz = frozen()["best_by_family"]["bart"]
    scores = pd.read_csv(scores_path or OUT / f"bart_corpus_w{int(fz['wording'])}.csv")
    scores = scores.rename(columns={a: f"s_{a}" for a in ASPECTS})
    d = d.merge(scores[["review_id", *[f"s_{a}" for a in ASPECTS]]], on="review_id", how="left")
    return d


def flags(d, source, threshold=None):
    x = d.copy()
    for a in ASPECTS:
        x[a] = (x[f"s_{a}"] >= threshold).astype(int) if source == "bart" else x[f"{source}_{a}"].astype(int)
    return x


def confident(d, band):
    s = d[[f"s_{a}" for a in ASPECTS]]
    return ((s <= band) | (s >= 1 - band)).all(axis=1)


def sample_weights(s):
    pop = read_eligible().groupby("stratum").size()
    n = s.groupby("stratum").size()
    return s.stratum.map(pop / n).to_numpy()


# models
def design(d, year=True):
    X = pd.DataFrame(index=d.index)
    X["const"] = 1.0
    for p in PARKS[1:]:
        X["park:" + p] = d.park.eq(p).astype(float)
    for a in ASPECTS:
        X[a] = d[a].astype(float)
        for p in PARKS[1:]:
            X[a + ":" + p] = X[a] * d.park.eq(p)
    if year:
        for v in sorted(d.year.dropna().unique())[1:]:
            X[f"year:{int(v)}"] = d.year.eq(v).astype(float)
    for v in ["matching", "unknown"]:
        if d.location.eq(v).any():
            X["loc:" + v] = d.location.eq(v).astype(float)
    return X


def park_contrasts(d, scenario, year=True):
    if year:
        d = d.dropna(subset=["year"])
    X = design(d, year)
    fit = ols_hc3(d.rating, X)
    rows = []
    for p in PARKS:
        g = d[d.park.eq(p)]
        for a in ASPECTS:
            pos = int(g[a].sum())
            row = dict(scenario=scenario, park=p, aspect=a, n=len(d), park_n=len(g), positives=pos,
                       estimate=np.nan, ci_low=np.nan, ci_high=np.nan)
            if min(pos, len(g) - pos) >= MIN_CELL:
                L = np.zeros(X.shape[1])
                L[X.columns.get_loc(a)] = 1
                if p != PARKS[0]:
                    L[X.columns.get_loc(f"{a}:{p}")] = 1
                t = fit.t_test(L)
                row.update(estimate=float(np.squeeze(t.effect)), ci_low=float(t.conf_int()[0][0]),
                           ci_high=float(t.conf_int()[0][1]))
            rows.append(row)
    return pd.DataFrame(rows)


def pooled_X(d, labels=None):
    X = pd.DataFrame({"const": 1.0}, index=d.index)
    for p in PARKS[1:]:
        X["park:" + p] = d.park.eq(p).astype(float)
    src = d if labels is None else labels
    for a in ASPECTS:
        X[a] = src[a].astype(float).to_numpy()
    return X


# analyses
def reference_test():
    m = pd.read_csv(MANIFEST)
    y = pd.read_csv(REFERENCE)[["review_id", *ASPECTS]]
    t = m[m.split.eq("test")].merge(y, on="review_id", validate="one_to_one")
    t["v"] = t.N_h / t.n_h
    return t


def propagation(d, bart_cut, rule_variant):
    t = reference_test()
    lab = read_eligible().drop(columns="text").merge(t[["review_id", "v", *ASPECTS]], on="review_id")
    lab = lab.merge(d[["review_id", *[f"s_{a}" for a in ASPECTS], *[f"{rule_variant}_{a}" for a in ASPECTS]]],
                    on="review_id", how="left")
    bart_test = pd.read_csv(OUT / f"bart_annotation_w{int(frozen()['best_by_family']['bart']['wording'])}.csv")
    lab = lab.drop(columns=[f"s_{a}" for a in ASPECTS]).merge(
        bart_test.rename(columns={a: f"s_{a}" for a in ASPECTS})[["review_id", *[f"s_{a}" for a in ASPECTS]]],
        on="review_id", validate="one_to_one")
    rules_all = rule_predictions(read_eligible())
    lab = lab.drop(columns=[f"{rule_variant}_{a}" for a in ASPECTS]).merge(
        rules_all[["review_id", *[f"{rule_variant}_{a}" for a in ASPECTS]]], on="review_id")
    N = len(read_eligible())
    rows = []

    def add(classifier, estimator, theta, cov, n):
        for k, a in enumerate(ASPECTS):
            j = 3 + k
            se = np.sqrt(cov[j, j])
            lo, hi = ci(theta[j], se)
            rows.append(dict(classifier=classifier, estimator=estimator, aspect=a, estimate=theta[j],
                             se=se, ci_low=lo, ci_high=hi, n=n))

    th, cv = weighted_ols(lab.rating, pooled_X(lab), lab.v, lab.stratum)
    add("reference", "labels_test", th, cv, len(lab))
    for clf in ["bart", "rules"]:
        pred_lab = flags(lab, "bart", bart_cut) if clf == "bart" else flags(lab, rule_variant)
        th, cv = weighted_ols(lab.rating, pooled_X(pred_lab), lab.v, lab.stratum)
        add(clf, "predicted_test", th, cv, len(lab))
        if clf == "bart":
            S = d[d.s_wait.notna()].copy()
            S = flags(S, "bart", bart_cut)
            wS = sample_weights(S)
        else:
            S = flags(d, rule_variant)
            wS = np.ones(len(S))
        th, cv = weighted_ols(S.rating, pooled_X(S), wS, S.stratum)
        add(clf, "naive_corpus", th, cv, len(S))
        if clf == "bart":
            for name, band in CONF_BANDS.items():
                keep = confident(S, band).to_numpy()
                th, cv = weighted_ols(S.rating[keep], pooled_X(S[keep]), wS[keep], S.stratum[keep])
                add(clf, name, th, cv, int(keep.sum()))
        th, cv = ppi_ols(S.rating, pooled_X(S), wS, S.stratum,
                         lab.rating, pooled_X(lab), pooled_X(pred_lab), lab.v, lab.stratum, N)
        add(clf, "ppi_corrected", th, cv, len(S) + len(lab))
    return pd.DataFrame(rows)


def prevalence(d, bart_cut, rule_variant):
    t = reference_test()
    lab = read_eligible().drop(columns="text").merge(t[["review_id", "v", *ASPECTS]], on="review_id")
    bart_test = pd.read_csv(OUT / f"bart_annotation_w{int(frozen()['best_by_family']['bart']['wording'])}.csv")
    lab = lab.merge(bart_test.rename(columns={a: f"s_{a}" for a in ASPECTS}), on="review_id")
    lab = lab.merge(rule_predictions(read_eligible())[["review_id", *[f"{rule_variant}_{a}" for a in ASPECTS]]],
                    on="review_id")
    S = d[d.s_wait.notna()].copy()
    rows = []
    for p in PARKS:
        Sp, Lp = S[S.park.eq(p)], lab[lab.park.eq(p)]
        Np = int(read_eligible().park.eq(p).sum())
        wS = sample_weights(S)[S.park.eq(p).to_numpy()]
        Dp = d[d.park.eq(p)]
        for a in ASPECTS:
            zS = (Sp[f"s_{a}"] >= bart_cut).astype(int)
            zhT = (Lp[f"s_{a}"] >= bart_cut).astype(int)
            est, se = ppi_mean(zS, wS, Sp.stratum, Lp[a], zhT, Lp.v, Lp.stratum, Np)
            ref = (Lp.v * Lp[a]).sum() / Lp.v.sum()
            rows.append(dict(park=p, aspect=a, bart_naive=(wS * zS).sum() / wS.sum(),
                             rules_naive=Dp[f"{rule_variant}_{a}"].mean(),
                             reference_weighted=ref, ppi=est, ppi_low=est - 1.96 * se, ppi_high=est + 1.96 * se,
                             n_sample=len(Sp), n_labelled=len(Lp)))
    return pd.DataFrame(rows)


def confidence_accuracy(bart_cut):
    t = reference_test()
    s = pd.read_csv(OUT / f"bart_annotation_w{int(frozen()['best_by_family']['bart']['wording'])}.csv")
    t = t.merge(s.rename(columns={a: f"s_{a}" for a in ASPECTS}), on="review_id")
    rows = []
    for name, band in CONF_BANDS.items():
        keep = confident(t, band)
        for subset, m in [("confident", keep), ("uncertain", ~keep)]:
            y, p = t.loc[m, ASPECTS], (t.loc[m, [f"s_{a}" for a in ASPECTS]].to_numpy() >= bart_cut).astype(int)
            rows.append(dict(band=name, subset=subset, n=int(m.sum()),
                             macro_f1=f1_score(y, p, average="macro", zero_division=0),
                             error_rate=float((y.to_numpy() != p).mean())))
    return pd.DataFrame(rows)


def location(d, bart_cut, rule_variant):
    rows = []
    S = d[d.s_wait.notna()]
    for label, frame in [("bart", flags(S, "bart", bart_cut)), ("rules", flags(d, rule_variant))]:
        for (p, loc), g in frame[frame.location.ne("unknown")].groupby(["park", "location"]):
            for a in ASPECTS:
                rows.append(dict(classifier=label, park=p, location=loc, aspect=a, n=len(g),
                                 positives=int(g[a].sum()), share=g[a].mean()))
    return pd.DataFrame(rows)


def main(scores_path=None):
    fz = frozen()
    bart = fz["best_by_family"]["bart"]
    cut, rule_variant = float(bart["threshold"]), fz["best_by_family"]["rules"]["method"]
    d = corpus_frame(scores_path)
    S = d[d.s_wait.notna()].copy()
    print(f"corpus {len(d)}, BART sample {len(S)}, threshold {cut}, rule variant {rule_variant}")

    # Park-specific rating differences: primary (BART) and sensitivity scenarios.
    sens = [park_contrasts(flags(S, "bart", cut), "bart_main")]
    sens += [park_contrasts(flags(S, "bart", t), f"bart_t{t}") for t in THRESHOLDS if t != cut]
    for name, band in CONF_BANDS.items():
        sens.append(park_contrasts(flags(S[confident(S, band)], "bart", cut), f"bart_{name}"))
    sens.append(park_contrasts(flags(S, "bart", cut), "bart_no_year", year=False))
    sens.append(park_contrasts(flags(d, rule_variant), f"rules_{rule_variant}_full"))
    sens.append(park_contrasts(flags(d, "strict"), "rules_strict_full"))
    sens = pd.concat(sens, ignore_index=True)
    sens.to_csv(OUT / "sensitivity.csv", index=False)
    sens[sens.scenario.eq("bart_main")].to_csv(OUT / "contrasts.csv", index=False)

    prevalence(d, cut, rule_variant).to_csv(OUT / "prevalence.csv", index=False)
    propagation(d, cut, rule_variant).to_csv(OUT / "propagation.csv", index=False)
    confidence_accuracy(cut).to_csv(OUT / "confidence_accuracy.csv", index=False)
    location(d, cut, rule_variant).to_csv(OUT / "location.csv", index=False)

    summary = d.groupby("park").agg(n=("rating", "size"), mean=("rating", "mean"),
                                    low_share=("rating", lambda x: x.le(2).mean()),
                                    five_share=("rating", lambda x: x.eq(5).mean()))
    summary.reindex(PARKS).to_csv(OUT / "rating_summary.csv")
    d.groupby(["park", "location"]).size().rename("n").to_csv(OUT / "location_counts.csv")
    print(pd.read_csv(OUT / "propagation.csv").pivot_table(index="aspect", columns=["classifier", "estimator"],
                                                           values="estimate").round(2).T.to_string())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", help="BART corpus-sample scores (default: results/bart_corpus_w<wording>.csv)")
    main(ap.parse_args().scores)

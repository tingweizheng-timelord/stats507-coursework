"""

Step 4: choose the complaint classifier on development labels, then test it once.

  python -m src.evaluate freeze   # dev only: rank 3 rule variants and 2 wordings x 4 BART cut-offs
  python -m src.evaluate test     # held-out test: frozen settings only, never re-selected
  python -m src.evaluate repeat   # agreement between the two labelling passes on 30 reviews
  python -m src.evaluate agreement --human human_repeat.csv   # optional human check

Reference labels (data/reference_labels_llm.csv) are LLM-generated under the written
annotation guideline; see docs/LABELING_PROTOCOL.md. Metrics therefore measure
agreement with these reference labels, not human-validated accuracy.

"""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from .config import ASPECTS, MANIFEST, OUT, PARKS, REFERENCE, ROOT, SEED, THRESHOLDS
from .prepare import read_eligible
from .rules import predict

BART_FILES = {0: OUT / "bart_annotation_w0.csv", 1: OUT / "bart_annotation_w1.csv"}


def load_reference(split):
    m = pd.read_csv(MANIFEST)
    y = pd.read_csv(REFERENCE)
    if y.review_id.duplicated().any() or not y[ASPECTS].isin([0, 1]).all().all():
        raise ValueError("Reference labels must be unique per review and binary.")
    keys = m if split == "all" else m[m.split.eq(split)]
    y = keys.merge(y[["review_id", *ASPECTS]], on="review_id", how="left", validate="one_to_one")
    if y[ASPECTS].isna().any().any():
        raise ValueError(f"{split} reference labels incomplete")
    y[ASPECTS] = y[ASPECTS].astype(int)
    y["park"] = y.stratum.str.split("|").str[0]
    y["weight"] = y.N_h / y.n_h
    return y


def aligned(frame, y, cols):
    k = y[["review_id"]].merge(frame[["review_id", *cols]], on="review_id", how="left", validate="one_to_one")
    if k[cols].isna().any().any():
        raise ValueError("Predictions missing for some annotated reviews.")
    return k[cols].to_numpy()


def candidates(y):
    """Yield (settings, binary prediction matrix) for every pre-specified configuration."""
    rules = predict(read_eligible().query("review_id in @y.review_id"))
    for variant in ["mention", "rule", "strict"]:
        yield {"family": "rules", "method": variant}, aligned(rules, y, [f"{variant}_{a}" for a in ASPECTS]).astype(int)
    for w, path in BART_FILES.items():
        s = aligned(pd.read_csv(path), y, ASPECTS)
        for t in THRESHOLDS:
            yield {"family": "bart", "method": "bart", "wording": w, "threshold": t}, (s >= t).astype(int)


def prediction(settings, y):
    for s, p in candidates(y):
        if all(s.get(k) == v for k, v in settings.items() if k in ("method", "wording", "threshold")):
            return p
    raise KeyError(settings)


def metric_rows(y, p, weights=None):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average=None, zero_division=0, sample_weight=weights)
    support = np.asarray(y).sum(axis=0)
    rows = [dict(aspect=a, precision=pr[i], recall=rc[i], f1=f1[i], positives=int(support[i]),
                 predicted=int(np.asarray(p)[:, i].sum())) for i, a in enumerate(ASPECTS)]
    rows.append(dict(aspect="macro", precision=pr.mean(), recall=rc.mean(), f1=f1.mean(),
                     positives=int(support.sum()), predicted=int(np.asarray(p).sum())))
    return rows


def bootstrap_macro_f1(y, p, strata, reps=2000, weights=None):
    """Stratified bootstrap (resample reviews within each park-by-rating stratum)."""
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    out = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        w = None if weights is None else np.asarray(weights)[idx]
        out.append(f1_score(y[idx], p[idx], average="macro", zero_division=0, sample_weight=w))
    return np.percentile(out, [2.5, 97.5])


def freeze():
    y = load_reference("dev")
    scored = []
    for settings, p in candidates(y):
        scored.append({**settings, "dev_macro_f1": f1_score(y[ASPECTS], p, average="macro", zero_division=0)})
    table = pd.DataFrame(scored).sort_values("dev_macro_f1", ascending=False)
    table.to_csv(OUT / "dev_selection.csv", index=False)
    best = {fam: table[table.family.eq(fam)].iloc[0].dropna().to_dict() for fam in ["rules", "bart"]}
    primary = table.iloc[0].dropna().to_dict()
    result = {"primary": primary, "best_by_family": best,
              "dev_reference_sha256": hashlib.sha256(y[["review_id", *ASPECTS]].to_csv(index=False).encode()).hexdigest(),
              "rule": "highest development macro F1; frozen before any test metric is computed"}
    (OUT / "frozen_settings.json").write_text(json.dumps(result, indent=2, default=float))
    print(table.to_string(index=False))
    print("PRIMARY:", primary)


def test():
    frozen = json.loads((OUT / "frozen_settings.json").read_text())
    y = load_reference("test")
    rows, errors, boot = [], [], []
    for fam, s in frozen["best_by_family"].items():
        p = prediction(s, y)
        name = s["method"] if fam == "rules" else f"bart_w{int(s['wording'])}_t{s['threshold']}"
        for scope, w in [("unweighted", None), ("weighted", y.weight.to_numpy())]:
            rows += [dict(family=fam, config=name, scope=scope, **r) for r in metric_rows(y[ASPECTS], p, w)]
        for park in PARKS:
            mask = y.park.eq(park).to_numpy()
            rows += [dict(family=fam, config=name, scope=park, **r) for r in metric_rows(y.loc[mask, ASPECTS], p[mask])]
        lo, hi = bootstrap_macro_f1(y[ASPECTS], p, y.stratum.to_numpy())
        wlo, whi = bootstrap_macro_f1(y[ASPECTS], p, y.stratum.to_numpy(), weights=y.weight.to_numpy())
        boot.append(dict(family=fam, config=name, ci_low=lo, ci_high=hi, weighted_ci_low=wlo, weighted_ci_high=whi))
        for i, a in enumerate(ASPECTS):
            for k, t, pr in zip(y.review_id, y[a], p[:, i]):
                if t != pr:
                    errors.append(dict(review_id=int(k), family=fam, aspect=a,
                                       error="false_positive" if pr else "false_negative"))
    pr, pb = prediction(frozen["best_by_family"]["rules"], y), prediction(frozen["best_by_family"]["bart"], y)
    Y, wt, st = y[ASPECTS].to_numpy(), y.weight.to_numpy(), y.stratum.to_numpy()
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(st == s) for s in np.unique(st)]
    diff = {"unweighted": [], "weighted": []}
    for _ in range(2000):
        i = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        for scope, w in [("unweighted", None), ("weighted", wt[i])]:
            diff[scope].append(f1_score(Y[i], pb[i], average="macro", zero_division=0, sample_weight=w)
                               - f1_score(Y[i], pr[i], average="macro", zero_division=0, sample_weight=w))
    pd.DataFrame([dict(scope=k, difference=f1_score(Y, pb, average="macro", zero_division=0,
                                                    sample_weight=None if k == "unweighted" else wt)
                       - f1_score(Y, pr, average="macro", zero_division=0, sample_weight=None if k == "unweighted" else wt),
                       ci_low=np.percentile(v, 2.5), ci_high=np.percentile(v, 97.5)) for k, v in diff.items()]
                 ).to_csv(OUT / "test_macro_f1_difference.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "test_metrics.csv", index=False)
    pd.DataFrame(boot).to_csv(OUT / "test_macro_f1_bootstrap.csv", index=False)
    pd.DataFrame(errors).to_csv(OUT / "test_errors.csv", index=False)
    out = pd.DataFrame(rows)
    print(out[out.aspect.eq("macro")].to_string(index=False))
    print(pd.DataFrame(boot).to_string(index=False))


def agreement(other_csv, out_name):
    from sklearn.metrics import cohen_kappa_score
    h = pd.read_csv(other_csv)[["review_id", *ASPECTS]]
    r = pd.read_csv(REFERENCE)[["review_id", *ASPECTS]]
    pair = h.merge(r, on="review_id", suffixes=("_second", "_first"), validate="one_to_one")
    rows = [dict(aspect=a, n=len(pair), positives_first=int(pair[a + "_first"].sum()),
                 positives_second=int(pair[a + "_second"].sum()),
                 agreement=(pair[a + "_second"] == pair[a + "_first"]).mean(),
                 kappa=cohen_kappa_score(pair[a + "_second"], pair[a + "_first"])) for a in ASPECTS]
    first = pair[[a + "_first" for a in ASPECTS]].to_numpy().ravel()
    second = pair[[a + "_second" for a in ASPECTS]].to_numpy().ravel()
    rows.append(dict(aspect="all", n=len(first), positives_first=int(first.sum()), positives_second=int(second.sum()),
                     agreement=(first == second).mean(), kappa=cohen_kappa_score(second, first)))
    out = pd.DataFrame(rows)
    (OUT / "diagnostics").mkdir(exist_ok=True)
    out.to_csv(OUT / "diagnostics" / out_name, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["freeze", "test", "repeat", "agreement"])
    p.add_argument("--human", help="CSV exported by annotation_tool.html (for the agreement stage)")
    a = p.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "test":
        test()
    elif a.stage == "repeat":
        agreement(ROOT / "data" / "repeat_labels_llm.csv", "repeat_agreement.csv")
    else:
        agreement(a.human, "human_reference_agreement.csv")

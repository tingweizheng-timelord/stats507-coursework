"""

Step 7: write every number quoted in the paper as LaTeX macros and tables.

  python -m src.report_values

Outputs: report/values.tex (macros), report/tab_data.tex, report/tab_test.tex,
report/tab_sensitivity.tex. The PDF therefore cannot drift from the result files.

"""

import json

import numpy as np
import pandas as pd

from .config import ASPECTS, OUT, PARKS, ROOT

REPORT = ROOT / "report"
NAME = {"wait": "Waiting", "price": "Prices", "food": "Food", "staff": "Staff", "crowd": "Crowding",
        "closure": "Closures"}
PTAG = {"California": "CA", "Paris": "Paris", "Hong Kong": "HK"}


def f2(x, signed=True):
    # Two decimals with a typographic minus; never prints -0.00.
    if pd.isna(x):
        return "--"
    x = 0.0 if abs(x) < 0.005 else x
    s = f"{x:.2f}"
    return s.replace("-", "$-$") if signed else s


def plain(x, d=2):
    # Plain number for siunitx table columns (siunitx typesets the minus sign).
    return "{--}" if pd.isna(x) else f"{0.0 if abs(x) < 0.5 * 10 ** -d else x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def n(x):
    return f"{int(round(x)):,}"


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def main():
    v = {}
    # data
    audit = pd.read_csv(OUT / "data_audit.csv").set_index("park")
    meta = json.loads((OUT / "data_metadata.json").read_text())
    rs = pd.read_csv(OUT / "rating_summary.csv").set_index("park")
    v.update(NRaw=n(meta["raw"]), NDedup=n(meta["deduplicated"]), NEligible=n(meta["eligible"]),
             NDup=n(meta["raw"] - meta["deduplicated"]), NNonEng=n(audit.non_english.sum()),
             NMissYear=n(audit.missing_year.sum()), MissYearPct=pct(audit.missing_year.sum() / meta["eligible"]),
             YearFirst=str(meta["years"][0]), YearLast=str(meta["years"][1]), MedianWords=n(meta["median_words"]),
             NLocations=n(meta["reviewer_locations"]))
    tf = json.loads((OUT / "rating_baseline.json").read_text())
    v.update(TfAcc=pct(tf["accuracy"]), TfMaj=pct(tf["majority_accuracy"]), TfTestN=n(tf["test_n"]))
    for p in PARKS:
        v[f"Mean{PTAG[p]}"] = f"{rs.loc[p, 'mean']:.2f}"
        v[f"Low{PTAG[p]}"] = pct(rs.loc[p, "low_share"])
    rows = [f"{p} & {n(audit.loc[p, 'raw'])} & {n(audit.loc[p, 'eligible_english'])} & {plain(rs.loc[p, 'mean'])} & "
            f"{plain(100 * rs.loc[p, 'low_share'], 1)} & {plain(100 * rs.loc[p, 'five_share'], 1)} & "
            f"{n(audit.loc[p, 'missing_year'])} \\\\" for p in PARKS]
    tot = rs.n.sum()
    rows.append("\\midrule\nAll parks & {} & {} & {} & {} & {} & {} \\\\".format(
        n(audit.raw.sum()), n(audit.eligible_english.sum()), plain((rs["mean"] * rs.n).sum() / tot),
        plain(100 * (rs.low_share * rs.n).sum() / tot, 1), plain(100 * (rs.five_share * rs.n).sum() / tot, 1),
        n(audit.missing_year.sum())))
    (REPORT / "tab_data.tex").write_text(
        "\\begin{tabular}{@{}l r r r "
        "r r r@{}}\n\\toprule\n"
        "Park & {Raw} & {Eligible} & {Mean} & {Low (\\%)} & {Top (\\%)} & {No year} \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # labels and checks
    ref = pd.read_csv(ROOT / "data" / "reference_labels_llm.csv")
    for split in ["dev", "test"]:
        r = ref[ref.split.eq(split)]
        for a in ASPECTS:
            v[f"Pos{split.capitalize()}{a.capitalize()}"] = n(r[a].sum())
    rp = ref.merge(pd.read_csv(OUT / "rule_predictions.csv"), on="review_id")
    fired = sum(rp[f"strict_{a}"].sum() for a in ASPECTS)
    v["RefStrictAgree"] = pct(sum((rp[f"strict_{a}"].eq(1) & rp[a].eq(1)).sum() for a in ASPECTS) / fired)
    v["RefStrictN"] = n(fired)
    rep = pd.read_csv(OUT / "diagnostics" / "repeat_agreement.csv").set_index("aspect")
    v.update(RepeatAgree=pct(rep.loc["all", "agreement"]), RepeatKappa=f2(rep.loc["all", "kappa"]),
             RepeatN=n(rep.loc["all", "n"]), RepeatKappaMin=f2(rep.drop("all").kappa.min()),
             RepeatKappaMax=f2(rep.drop("all").kappa.max()))
    sim = json.loads((OUT / "diagnostics" / "ppi_simulation.json").read_text())
    san = pd.read_csv(OUT / "diagnostics" / "sanity_check.csv")
    sd = sim["design"]
    v.update(SimNaive=f2(sim["naive_mean"]), SimPPI=f"{sim['ppi_mean']:.3f}".replace("-", "$-$"),
             SimCoverPct=pct(sim["ppi_coverage_95"], 0), SimReps=n(sim["reps"]),
             SimNaiveLo=f2(sim["naive_central95"][0]), SimNaiveHi=f2(sim["naive_central95"][1]),
             SimPPILo=f2(sim["ppi_central95"][0]), SimPPIHi=f2(sim["ppi_central95"][1]),
             SimPop=n(sd["population"]), SimPred=n(sd["predicted"]), SimLab=n(sd["labelled"]),
             SimPrevPct=pct(sd["prevalence"], 0), SimRecall=f"{sd['recall']:g}",
             SimFPRLow=f"{sd['false_positive_rate'][0]:g}", SimFPRHigh=f"{sd['false_positive_rate'][1]:g}",
             SimCut=f"{sd['low_rating_cutoff']:g}",
             SanityMaxDiff=f"{(san.fp32 - san.bf16).abs().max():.3f}", SanityN=n(len(san)))
    rfp = pd.read_csv(OUT / "diagnostics" / "rule_false_positives.csv").set_index("aspect")
    v["RuleFPHighShare"] = pct(rfp.share_fp_in_high_rating_strata.iloc[0], 0)
    v["RuleFPNearShare"] = pct(rfp.praise_or_negation_nearby.sum() / rfp.false_positives.sum(), 0)
    v["RuleFPNearN"] = n(rfp.false_positives.sum())

    # selection and test
    sel = pd.read_csv(OUT / "dev_selection.csv")
    fz = json.loads((OUT / "frozen_settings.json").read_text())
    best_rule, best_bart = sel[sel.family.eq("rules")].iloc[0], sel[sel.family.eq("bart")].iloc[0]
    v.update(DevRule=f2(best_rule.dev_macro_f1), DevBart=f2(best_bart.dev_macro_f1),
             DevCue=f2(sel[sel.method.eq("rule")].dev_macro_f1.iloc[0]),
             DevStrict=f2(sel[sel.method.eq("strict")].dev_macro_f1.iloc[0]),
             DevBartWOne=f2(sel[sel.family.eq("bart") & sel.wording.eq(1)].dev_macro_f1.max()),
             BartCut=f"{float(fz['best_by_family']['bart']['threshold']):g}")
    tm = pd.read_csv(OUT / "test_metrics.csv")
    bs = pd.read_csv(OUT / "test_macro_f1_bootstrap.csv").set_index("family")
    dif = pd.read_csv(OUT / "test_macro_f1_difference.csv").set_index("scope")
    for scope, tag in [("unweighted", "U"), ("weighted", "W")]:
        v[f"Diff{tag}"] = f2(dif.loc[scope, "difference"])
        v[f"Diff{tag}Lo"], v[f"Diff{tag}Hi"] = f2(dif.loc[scope, "ci_low"]), f2(dif.loc[scope, "ci_high"])
    get = lambda fam, scope, a: tm[tm.family.eq(fam) & tm.scope.eq(scope) & tm.aspect.eq(a)].iloc[0]
    for fam, tag in [("rules", "Rule"), ("bart", "Bart")]:
        u, w, b = get(fam, "unweighted", "macro"), get(fam, "weighted", "macro"), bs.loc[fam]
        v[f"Test{tag}F"], v[f"Test{tag}Fw"] = f2(u.f1), f2(w.f1)
        v[f"Test{tag}Pw"], v[f"Test{tag}Rw"] = f2(w.precision), f2(w.recall)
        v[f"Test{tag}FLo"], v[f"Test{tag}FHi"] = f2(b.ci_low), f2(b.ci_high)
        v[f"Test{tag}FwLo"], v[f"Test{tag}FwHi"] = f2(b.weighted_ci_low), f2(b.weighted_ci_high)
        for a in ASPECTS:
            v[f"{tag}Fw{a.capitalize()}"] = f2(get(fam, "weighted", a).f1)
            v[f"{tag}Pw{a.capitalize()}"] = f2(get(fam, "weighted", a).precision)
        for p in PARKS:
            v[f"Test{tag}F{PTAG[p]}"] = f2(get(fam, p, "macro").f1)
    err = pd.read_csv(OUT / "test_errors.csv")
    for fam, tag in [("rules", "Rule"), ("bart", "Bart")]:
        e = err[err.family.eq(fam)]
        for a in ASPECTS:
            v[f"{tag}FP{a.capitalize()}"] = n((e.aspect.eq(a) & e.error.eq("false_positive")).sum())
            v[f"{tag}FN{a.capitalize()}"] = n((e.aspect.eq(a) & e.error.eq("false_negative")).sum())
        v[f"{tag}FPAll"] = n(e.error.eq("false_positive").sum())
        v[f"{tag}FNAll"] = n(e.error.eq("false_negative").sum())
    man = pd.read_csv(ROOT / "data" / "annotation_manifest.csv")
    man["park"] = man.stratum.str.split("|").str[0]
    tpark = ref[ref.split.eq("test")].merge(man[["review_id", "park"]], on="review_id")
    bfp = err[err.family.eq("bart") & err.error.eq("false_positive")].merge(man[["review_id", "park"]], on="review_id")
    for p in PARKS:
        v[f"TestPos{PTAG[p]}"] = n(tpark[tpark.park.eq(p)][ASPECTS].to_numpy().sum())
        v[f"TestN{PTAG[p]}"] = n(tpark.park.eq(p).sum())
        v[f"BartFP{PTAG[p]}"] = n(bfp.park.eq(p).sum())
    sc_t = pd.read_csv(OUT / "bart_annotation_w0.csv").melt(id_vars="review_id", value_vars=ASPECTS,
                                                             var_name="aspect", value_name="score")
    eb = err[err.family.eq("bart")].merge(sc_t, on=["review_id", "aspect"])
    v["ConfFPShare"] = pct((eb[eb.error.eq("false_positive")].score >= 0.8).mean(), 0)
    v["ConfFNShare"] = pct((eb[eb.error.eq("false_negative")].score <= 0.2).mean(), 0)
    ca = pd.read_csv(OUT / "confidence_accuracy.csv")
    c2 = ca[ca.band.eq("confident_0.2")].set_index("subset")
    v.update(ConfErr=pct(c2.loc["confident", "error_rate"]), UncErr=pct(c2.loc["uncertain", "error_rate"]))

    # Table II: per-aspect test performance (population-weighted P/R/F1 and sample F1), one column wide
    ref_t = ref[ref.split.eq("test")]
    body = []
    for a in ASPECTS:
        cells = [NAME[a], str(int(ref_t[a].sum()))]
        for fam in ["rules", "bart"]:
            w, u = get(fam, "weighted", a), get(fam, "unweighted", a)
            cells += [f"{w.precision:.2f}", f"{w.recall:.2f}", f"{w.f1:.2f}", f"{u.f1:.2f}"]
        body.append(" & ".join(cells) + " \\\\")
    macro_cells = ["Macro", ""]
    for fam in ["rules", "bart"]:
        w, u = get(fam, "weighted", "macro"), get(fam, "unweighted", "macro")
        macro_cells += [f"{w.precision:.2f}", f"{w.recall:.2f}", f"{w.f1:.2f}", f"{u.f1:.2f}"]
    (REPORT / "tab_test.tex").write_text(
        "\\begin{tabular}{@{}l c cccc cccc@{}}\n\\toprule\n"
        "& & \\multicolumn{4}{c}{Keyword rule} & \\multicolumn{4}{c}{BART} \\\\\n"
        "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\n"
        "& & \\multicolumn{3}{c}{Population} & Sample & \\multicolumn{3}{c}{Population} & Sample \\\\\n"
        "Aspect & Pos. & P & R & F1 & F1 & P & R & F1 & F1 \\\\\n\\midrule\n"
        + "\n".join(body) + "\n\\midrule\n" + " & ".join(macro_cells) + " \\\\\n"
        + "\\bottomrule\n\\end{tabular}\n")
    for fam, tag in [("rules", "Rule"), ("bart", "Bart")]:
        b = bs.loc[fam]
        v[f"Test{tag}FCI"] = f"{b.ci_low:.2f} to {b.ci_high:.2f}"
        v[f"Test{tag}FwCI"] = f"{b.weighted_ci_low:.2f} to {b.weighted_ci_high:.2f}"

    # corpus results
    sc = pd.read_csv(OUT / "bart_corpus_w0.csv")
    v.update(BartN=n(len(sc)), BartPerPark=n(len(sc) / 3), BartMultiWin=pct((sc.n_windows > 1).mean()))
    v["NOverlapTest"] = n(sc.review_id.isin(ref[ref.split.eq("test")].review_id).sum())
    v["ConfTwoShare"] = pct(((sc[ASPECTS] <= 0.2) | (sc[ASPECTS] >= 0.8)).all(axis=1).mean())
    prev = pd.read_csv(OUT / "prevalence.csv")
    for _, r in prev.iterrows():
        t = PTAG[r.park] + r.aspect.capitalize()
        v[f"Prev{t}"], v[f"Bart{t}"], v[f"Rule{t}"] = pct(r.ppi, 0), pct(r.bart_naive, 0), pct(r.rules_naive, 0)
        v[f"Prev{t}D"] = pct(r.ppi, 1)
        v[f"Prev{t}Lo"], v[f"Prev{t}Hi"] = pct(max(r.ppi_low, 0), 0), pct(r.ppi_high, 0)
    sens = pd.read_csv(OUT / "sensitivity.csv")
    rule_scn = [s for s in sens.scenario.unique() if s.startswith("rules_") and not s.startswith("rules_strict")][0]
    for scen, tag in [("bart_main", "B"), (rule_scn, "R")]:
        part = sens[sens.scenario.eq(scen)]
        for _, r in part.iterrows():
            t = tag + PTAG[r.park] + r.aspect.capitalize()
            v[t], v[t + "Abs"] = f2(r.estimate), f2(abs(r.estimate), signed=False)
            v[t + "Lo"], v[t + "Hi"] = f2(r.ci_low), f2(r.ci_high)
        v[f"NReg{'Bart' if tag == 'B' else 'Rule'}"] = n(part.n.iloc[0])
    piv = sens.pivot_table(index=["park", "aspect"], columns="scenario", values="estimate")
    thr = [c for c in piv.columns if c.startswith("bart_t")]
    v["ThrShiftMax"] = f2((piv[thr].sub(piv.bart_main, axis=0)).abs().max().max())
    v["NoYearShiftMax"] = f2((piv.bart_no_year - piv.bart_main).abs().max())
    for band, tag in [("bart_confident_0.2", "Two"), ("bart_confident_0.1", "One")]:
        dlt = (piv[band] - piv.bart_main).dropna()
        v[f"Conf{tag}MedShift"], v[f"Conf{tag}MaxShift"] = f2(dlt.abs().median()), f2(dlt.abs().max())
        v[f"Conf{tag}SignFlip"] = n(((piv[band] * piv.bart_main) < 0).sum())
        v[f"Conf{tag}Estimable"] = n(len(dlt))
        v[f"Conf{tag}N"] = n(sens[sens.scenario.eq(band)].n.iloc[0])
    trows = []
    for a in ASPECTS:
        cells = []
        for p in PARKS:
            cells += [f2(piv.loc[(p, a), "bart_main"]), f2(piv.loc[(p, a), "bart_confident_0.2"])]
        trows.append(f"{NAME[a]} & " + " & ".join(cells) + " \\\\")
    (REPORT / "tab_sensitivity.tex").write_text(
        "\\begin{tabular}{@{}l *{6}{r}@{}}\n\\toprule\n& \\multicolumn{2}{c}{California} & "
        "\\multicolumn{2}{c}{Paris} & \\multicolumn{2}{c}{Hong Kong} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n"
        "Aspect & {All} & {High} & {All} & {High} & {All} & {High} \\\\\n\\midrule\n"
        + "\n".join(trows) + "\n\\bottomrule\n\\end{tabular}\n")
    prop = pd.read_csv(OUT / "propagation.csv")
    for _, r in prop.iterrows():
        t = {"labels_test": "Lab", "predicted_test": "PredT", "naive_corpus": "Naive", "confident_0.2": "ConfTwo",
             "confident_0.1": "ConfOne", "ppi_corrected": "PPI"}[r.estimator]
        c = {"reference": "", "bart": "B", "rules": "R"}[r.classifier]
        k = f"P{c}{t}{r.aspect.capitalize()}"
        v[k], v[k + "Abs"], v[k + "SE"] = f2(r.estimate), f2(abs(r.estimate), signed=False), f2(r.se)
        v[k + "Lo"], v[k + "Hi"] = f2(r.ci_low), f2(r.ci_high)
        v[k + "AbsLo"], v[k + "AbsHi"] = f2(abs(r.ci_high), signed=False), f2(abs(r.ci_low), signed=False)
    v["ConfTwoNPooled"] = n(prop[prop.classifier.eq("bart") & prop.estimator.eq("confident_0.2")].n.iloc[0])
    se = prop[prop.classifier.eq("bart")].pivot_table(index="aspect", columns="estimator", values="se")
    ratio = se.ppi_corrected / se.naive_corpus
    v["PPIWidthMin"], v["PPIWidthMax"] = f"{ratio.min():.1f}", f"{ratio.max():.1f}"
    loc = pd.read_csv(OUT / "location.csv")
    for (p, l), g in loc[loc.classifier.eq("bart")].groupby(["park", "location"]):
        t = PTAG[p] + ("Match" if l == "matching" else "Non")
        v[f"LocN{t}"] = n(g.n.iloc[0])
        for a in ASPECTS:
            v[f"Loc{t}{a.capitalize()}"] = pct(g.set_index("aspect").loc[a, "share"], 0)
    (REPORT / "values.tex").write_text("% generated by src/report_values.py, do not edit\n" +
                                       "\n".join(macro(k, val) for k, val in sorted(v.items())) + "\n")
    print(f"{len(v)} macros written")


if __name__ == "__main__":
    main()

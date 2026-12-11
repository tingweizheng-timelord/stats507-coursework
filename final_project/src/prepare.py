"""

Step 1: clean the source data, screen language, and audit eligibility.

Usage:  python -m src.prepare [--csv data/DisneylandReviews.csv] [--workers 2]

The 300-review annotation manifest was drawn once (seed 507, nine park-by-rating strata)
and is frozen in data/annotation_manifest.csv. This script verifies it against the
eligible corpus instead of redrawing it, so labels stay attached to the same reviews.

"""

import argparse
import hashlib
import json
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA, ELIGIBLE, MANIFEST, MATCH, MIRROR, OUT, PARKS, SEED, SOURCE_SHA256

BRANCH = {"Disneyland_California": "California", "Disneyland_Paris": "Paris",
          "Disneyland_HongKong": "Hong Kong"}


def get_data(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading public mirror to {path} ...")
        urllib.request.urlretrieve(MIRROR, path)
    return path


def classify_chunk(texts):
    import langid
    return [langid.classify(t[:4000])[0] for t in texts]


def prepare(path: Path, workers: int = 2) -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    path = get_data(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        print("WARNING: source file differs from the analysed mirror; counts may differ.")
    try:
        raw = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        raw = pd.read_csv(path, encoding="latin1")
    expected = {"Review_ID", "Rating", "Year_Month", "Reviewer_Location", "Review_Text", "Branch"}
    assert expected <= set(raw.columns), f"Unexpected columns: {raw.columns.tolist()}"
    raw["park"] = raw.Branch.map(BRANCH)

    d = raw.drop_duplicates("Review_ID").copy()
    d["text"] = d.Review_Text.fillna("").astype(str).str.strip()
    d["rating"] = pd.to_numeric(d.Rating, errors="coerce")
    d["valid"] = d.text.ne("") & d.rating.isin([1, 2, 3, 4, 5]) & d.park.notna() & d.Review_ID.notna()
    valid = d[d.valid].copy()

    texts = valid.text.tolist()
    if workers > 1:
        chunks = [texts[i:i + 500] for i in range(0, len(texts), 500)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            valid["language"] = [lang for block in pool.map(classify_chunk, chunks) for lang in block]
    else:
        valid["language"] = classify_chunk(texts)
    q = valid[valid.language.eq("en")].copy()

    q["year"] = pd.to_numeric(q.Year_Month.astype(str).str.extract(r"^(\d{4})-\d{1,2}$")[0], errors="coerce")
    loc = q.Reviewer_Location.fillna("").astype(str).str.strip()
    q["location"] = np.where(loc.str.lower().isin(["", "missing", "unknown", "nan"]), "unknown",
                             np.where(loc.eq(q.park.map(MATCH)), "matching", "nonmatching"))
    q["rating_group"] = np.select([q.rating.le(2), q.rating.eq(3)], ["1-2", "3"], default="4-5")
    q["stratum"] = q.park + "|" + q.rating_group
    q["words"] = q.text.str.split().str.len()
    out = q.rename(columns={"Review_ID": "review_id"})[
        ["review_id", "park", "rating", "rating_group", "stratum", "year", "location", "words", "text"]]
    out = out.reset_index(drop=True)
    out.to_pickle(ELIGIBLE)

    audit = pd.DataFrame({"raw": raw.groupby("park").size(), "deduplicated": d.groupby("park").size(),
                          "valid": valid.groupby("park").size(),
                          "eligible_english": q.groupby("park").size()}).reindex(PARKS)
    audit["duplicates"] = audit.raw - audit.deduplicated
    audit["invalid"] = audit.deduplicated - audit.valid
    audit["non_english"] = audit.valid - audit.eligible_english
    audit["missing_year"] = q.groupby("park").year.apply(lambda x: int(x.isna().sum())).reindex(PARKS)
    audit["median_words"] = q.groupby("park").words.median().reindex(PARKS)
    audit.index.name = "park"
    audit.to_csv(OUT / "data_audit.csv")
    meta = {"source_sha256": digest, "raw": len(raw), "deduplicated": len(d), "eligible": len(out),
            "language_method": "langid, first 4000 characters, top language 'en'", "seed": SEED,
            "years": [int(q.year.min()), int(q.year.max())], "median_words": float(q.words.median()),
            "reviewer_locations": int(q.Reviewer_Location.nunique())}
    (OUT / "data_metadata.json").write_text(json.dumps(meta, indent=2))
    check_manifest(out)
    print(audit.to_string())
    print(meta)
    return out


def make_manifest(d: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    parts = []
    for i, (stratum, g) in enumerate(d.groupby("stratum", sort=True)):
        nd, nt = 11 + (i == 0), 22 + 2 * (i == 0)
        ids = rng.choice(g.review_id.to_numpy(), nd + nt, replace=False)
        parts += [{"review_id": int(k), "split": "dev" if j < nd else "test", "stratum": stratum,
                   "N_h": len(g), "n_h": nd if j < nd else nt} for j, k in enumerate(ids)]
    m = pd.DataFrame(parts)
    m["repeat"] = 0
    m.loc[rng.choice(m.index, 30, replace=False), "repeat"] = 1
    return m


def check_manifest(d: pd.DataFrame) -> None:
    if not MANIFEST.exists():
        m = make_manifest(d)
        m.to_csv(MANIFEST, index=False)
        m[["review_id", "split", "repeat"]].sample(frac=1, random_state=SEED).to_csv(
            DATA / "annotation_blind_ids.csv", index=False)
    m = pd.read_csv(MANIFEST)
    sizes = d.groupby("stratum").size()
    assert m.review_id.is_unique and len(m) == 300
    assert m.review_id.isin(d.review_id).all(), "Manifest IDs missing from eligible corpus"
    assert (m.N_h == m.stratum.map(sizes)).all(), "Stratum sizes changed; manifest weights invalid"
    print("Frozen manifest verified:", m.split.value_counts().to_dict(), "repeat =", int(m.repeat.sum()))


def read_eligible() -> pd.DataFrame:
    return pd.read_pickle(ELIGIBLE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=DATA / "DisneylandReviews.csv")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    prepare(a.csv, a.workers)

"""

Step 3: zero-shot complaint scoring with Hugging Face facebook/bart-large-mnli.

Each (review, aspect-hypothesis) pair is an independent NLI problem. The aspect score is
the entailment probability after discarding the neutral logit (multi-label setting):
    s = exp(l_entail) / (exp(l_entail) + exp(l_contradict)).

Usage examples
  python -m src.infer --annotation all --wording 0 --output results/bart_annotation_w0.csv
  python -m src.infer --cap 1000 --wording 0 --output results/bart_corpus_w0.csv
Scores are cached by review ID; a rerun resumes. Settings are checked against a JSON sidecar.

"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ASPECTS, HYPOTHESES, MANIFEST, MAX_LENGTH, MODEL, OUT, REVISION, SEED
from .prepare import read_eligible

def sample(d: pd.DataFrame, cap: int) -> pd.DataFrame:
    parts = []
    for _, g in d.groupby("park", sort=True):
        if len(g) <= cap:
            parts.append(g)
            continue
        counts = g.groupby("rating_group").size()
        target = counts * cap / len(g)
        alloc = target.astype(int)
        for k in (target - alloc).sort_values(ascending=False).index[: cap - alloc.sum()]:
            alloc[k] += 1
        for group, n in alloc.items():
            if n:
                parts.append(g[g.rating_group.eq(group)].sample(n=int(n), random_state=SEED))
    return pd.concat(parts).sort_values("review_id")


def load_model(model: str = MODEL, bf16: bool = True, threads: int = 2):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(threads)
    opts = {"revision": REVISION} if model == MODEL else {}
    tok = AutoTokenizer.from_pretrained(model, **opts)
    dtype = torch.bfloat16 if bf16 else torch.float32
    net = AutoModelForSequenceClassification.from_pretrained(model, dtype=dtype, **opts).eval()
    ids = {k.lower(): v for k, v in net.config.label2id.items()}
    ent = next(v for k, v in ids.items() if k.startswith("entail"))
    con = next(v for k, v in ids.items() if k.startswith("contrad"))
    return tok, net, ent, con


def score_pairs(tok, net, ent, con, premises, hypotheses, max_length=MAX_LENGTH):
    import torch
    enc = tok(premises, hypotheses, padding=True, truncation="only_first",
              max_length=max_length, return_tensors="pt")
    with torch.inference_mode():
        logits = net(**enc).logits[:, [con, ent]].float()
    return torch.softmax(logits, dim=1)[:, 1].numpy()


def windows(tok, text, size, stride):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= size:
        return [text]
    starts = range(0, max(1, len(ids) - stride), size - stride)
    return [tok.decode(ids[s:s + size]) for s in starts]


def run(d, output: Path, model=MODEL, wording=0, batch_reviews=8, max_length=MAX_LENGTH,
        bf16=True, threads=2):
    prev = pd.read_csv(output) if output.exists() else pd.DataFrame(columns=["review_id", *ASPECTS])
    pending = d[~d.review_id.isin(set(prev.review_id.astype(int)))].sort_values("words")
    if pending.empty:
        return prev
    tok, net, ent, con = load_model(model, bf16, threads)
    size = max_length - 32
    start, rows = time.monotonic(), []
    for i in range(0, len(pending), batch_reviews):
        part = pending.iloc[i:i + batch_reviews]
        units = [(k, w) for k, t in zip(part.review_id, part.text) for w in windows(tok, t, size, 48)]
        premises = [w for _, w in units for _ in ASPECTS]
        hyps = HYPOTHESES[wording] * len(units)
        step = 24
        s = np.concatenate([score_pairs(tok, net, ent, con, premises[j:j + step], hyps[j:j + step], max_length)
                            for j in range(0, len(premises), step)]).reshape(-1, len(ASPECTS))
        frame = pd.DataFrame(s, columns=ASPECTS).assign(review_id=[k for k, _ in units])
        best = frame.groupby("review_id", sort=False).max()
        best["n_windows"] = frame.groupby("review_id", sort=False).size()
        rows += [dict(review_id=int(k), **r) for k, r in best.to_dict("index").items()]
        if len(rows) >= 48 or i + batch_reviews >= len(pending):
            pd.DataFrame(rows).to_csv(output, index=False, mode="a", header=not output.exists())
            rows = []
            done = min(i + batch_reviews, len(pending))
            print(f"wording {wording}: {done}/{len(pending)} reviews, {time.monotonic() - start:.0f}s", flush=True)
    return pd.read_csv(output)


def select(annotation=None, cap=None):
    d = read_eligible()
    if annotation:
        m = pd.read_csv(MANIFEST)
        if annotation != "all":
            m = m[m.split.eq(annotation)]
        return d[d.review_id.isin(m.review_id)], f"annotation {annotation}"
    return sample(d, cap), f"cap {cap} per park"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotation", choices=["dev", "test", "all"])
    p.add_argument("--cap", type=int, default=1000)
    p.add_argument("--wording", type=int, choices=[0, 1], default=0)
    p.add_argument("--batch", type=int, default=8, help="reviews per forward pass (x6 pairs)")
    p.add_argument("--max-length", type=int, default=MAX_LENGTH)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--fp32", action="store_true", help="use float32 instead of bfloat16")
    p.add_argument("--output", type=Path, default=OUT / "bart_scores.csv")
    a = p.parse_args()
    d, label = select(a.annotation, a.cap)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": a.model if hasattr(a, "model") else MODEL, "revision": REVISION, "wording": a.wording,
            "hypotheses": HYPOTHESES[a.wording], "max_length": a.max_length, "bf16": not a.fp32,
            "sample": label, "n": len(d),
            "score": "softmax over (contradiction, entailment) logits; not calibrated"}
    side = a.output.with_suffix(".json")
    if a.output.exists() and side.exists():
        old = json.loads(side.read_text())
        for k in ("revision", "wording", "max_length", "bf16", "sample"):
            if old[k] != meta[k]:
                raise ValueError(f"Cache setting '{k}' differs; use a new --output path")
    side.write_text(json.dumps(meta, indent=2))
    t0 = time.monotonic()
    out = run(d, a.output, MODEL, a.wording, a.batch, a.max_length, not a.fp32, a.threads)
    meta["seconds_this_run"] = round(time.monotonic() - t0, 1)
    meta["complete"] = bool(set(out.review_id) >= set(d.review_id))
    side.write_text(json.dumps(meta, indent=2))

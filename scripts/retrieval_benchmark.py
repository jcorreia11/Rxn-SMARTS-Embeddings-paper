"""Quantitative nearest-neighbour retrieval benchmark (Reviewer 1, comment 4).

The published section 3.5 supports its retrieval claim with three hand-picked queries.
This script replaces anecdote with aggregate metrics over a large random sample of
labelled queries, and compares the pretrained embeddings against the baselines the
reviewer asked for, structural fingerprints among them.

Relevance. A retrieved neighbour counts as relevant when it shares the query's EC label
at the evaluated depth. Retrieval is run once per method and then scored at each depth,
since the ranking does not depend on the label granularity.

Why whole reaction groups are excluded. RetroRules stores each reaction at several radii,
so a query's radius-siblings are near-duplicates of itself. Excluding only the query
measures near-duplicate recovery and flatters every method. Group-excluded numbers are
the headline here; --self-excluded-too additionally reports the inflated variant, which
is informative in its own right.

Usage:
    python scripts/retrieval_benchmark.py --n-queries 5000 \
        --output results/final/3g-retrieval/medium.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nearest_neighbors import load_ec_labels  # noqa: E402
from rxn_smarts_embeddings.evaluation.ec_labels import primary_ec  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_RAW = [
    "data/raw/retrorules-v3.0-metanetx.csv",
    "data/raw/retrorules-v3.0-rhea.csv",
]
K_VALUES = (1, 5, 10)


def ec_at_depth(ecs_field: str, depth: int) -> str | None:
    """Primary EC truncated to *depth*, or None when absent or a placeholder.

    Uses the same helper as train_ec_classifier.py so retrieval relevance and the
    reported classification labels agree. Codes whose components at this depth are
    the "-" placeholder carry no class information and are treated as unlabelled.
    """
    lab = primary_ec(ecs_field, depth)
    if lab is None:
        return None
    parts = lab.split(".")
    if len(parts) < depth or any(c.strip() in ("", "-") for c in parts):
        return None
    return lab


def load_groups(validated: str, smarts_list: list[str]) -> np.ndarray:
    import pandas as pd

    df = pd.read_csv(validated)
    m = dict(zip(df["smarts"], df["reaction_group"]))
    return np.array([m.get(s, s) for s in smarts_list], dtype=object)


# --------------------------------------------------------------------------- scoring


def score_ranking(
    neigh: np.ndarray, qlabels: list[str | None], labels: np.ndarray, depth: int
) -> dict:
    """Precision@k, R@10 and MRR for one method at one EC depth.

    ``neigh`` is (n_queries, K) of candidate indices, already exclusion-filtered and
    ordered by decreasing similarity.
    """
    tally: dict[str, list[float]] = defaultdict(list)
    for qi, ql in enumerate(qlabels):
        if ql is None:
            continue
        row = neigh[qi]
        rel = np.array(
            [labels[c] == ql if c >= 0 else False for c in row], dtype=bool
        )
        for k in K_VALUES:
            tally[f"P@{k}"].append(float(rel[:k].mean()))
        n_rel_total = int((labels == ql).sum())
        # the query itself is never a candidate, so it cannot be recalled
        denom = min(10, max(n_rel_total - 1, 0))
        tally["R@10"].append(float(rel[:10].sum() / denom) if denom else np.nan)
        hit = np.flatnonzero(rel)
        tally["MRR"].append(1.0 / (hit[0] + 1) if hit.size else 0.0)

    out = {}
    for metric, vals in tally.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[~np.isnan(arr)]
        out[metric] = {
            "mean": float(arr.mean()),
            "sem": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
            "n": int(len(arr)),
        }
    return out


# ------------------------------------------------------------------- retrieval cores


def _topk_dense(
    mat: np.ndarray,
    qidx: np.ndarray,
    excl: list[np.ndarray],
    k: int,
    chunk: int = 256,
) -> np.ndarray:
    """Top-k by cosine over L2-normalized rows of *mat*, excluding per-query indices."""
    out = np.full((len(qidx), k), -1, dtype=np.int64)
    for s in range(0, len(qidx), chunk):
        block = qidx[s : s + chunk]
        sims = mat[block] @ mat.T
        for r, (qi, ex) in enumerate(zip(block, excl[s : s + chunk])):
            sims[r, ex] = -np.inf
            sims[r, qi] = -np.inf
            part = np.argpartition(-sims[r], k)[:k]
            out[s + r] = part[np.argsort(-sims[r][part])]
    return out


def _topk_sparse(mat, qidx: np.ndarray, excl, k: int, chunk: int = 256) -> np.ndarray:
    out = np.full((len(qidx), k), -1, dtype=np.int64)
    for s in range(0, len(qidx), chunk):
        block = qidx[s : s + chunk]
        sims = np.asarray((mat[block] @ mat.T).todense())
        for r, (qi, ex) in enumerate(zip(block, excl[s : s + chunk])):
            sims[r, ex] = -np.inf
            sims[r, qi] = -np.inf
            part = np.argpartition(-sims[r], k)[:k]
            out[s + r] = part[np.argsort(-sims[r][part])]
    return out


_FP_CACHE: dict[int, tuple[list, np.ndarray]] = {}


def _fingerprints(smarts_list):
    """Fingerprints for the whole corpus, computed once per process."""
    key = len(smarts_list)
    if key in _FP_CACHE:
        return _FP_CACHE[key]
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    from similarity_correlation import reaction_fingerprint

    logger.info("Computing %d reaction fingerprints ...", len(smarts_list))
    fps = [reaction_fingerprint(s) for s in smarts_list]
    ok = np.array([f is not None for f in fps])
    logger.info("  %d/%d parsed (%.1f%%)", ok.sum(), len(fps), 100 * ok.mean())
    # unparsed rows must never be retrieved; give them an empty fingerprint
    from rdkit.DataStructs import ExplicitBitVect

    nbits = fps[int(np.flatnonzero(ok)[0])].GetNumBits()
    empty = ExplicitBitVect(nbits)
    fps = [f if f is not None else empty for f in fps]
    _FP_CACHE[key] = (fps, ok)
    return fps, ok


def topk_fingerprint(smarts_list, qidx, excl, k, n_jobs=1) -> np.ndarray:
    """Top-k by Tanimoto over RDKit structural reaction fingerprints."""
    from rdkit import DataStructs

    fps, ok = _fingerprints(smarts_list)

    out = np.full((len(qidx), k), -1, dtype=np.int64)
    for r, qi in enumerate(qidx):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[qi], fps))
        sims[excl[r]] = -1.0
        sims[qi] = -1.0
        sims[~ok] = -1.0
        part = np.argpartition(-sims, k)[:k]
        out[r] = part[np.argsort(-sims[part])]
        if (r + 1) % 500 == 0:
            logger.info("  fingerprint query %d/%d", r + 1, len(qidx))
    return out


def topk_hybrid(
    smarts_list, embn: np.ndarray, qidx, excl, k, weight: float = 0.5
) -> np.ndarray:
    """Top-k by a convex blend of embedding cosine and fingerprint Tanimoto.

    Both scores already live on a comparable [0, 1]-ish scale (cosine over
    L2-normalized vectors, Tanimoto over bit vectors), so they are combined
    directly rather than rank-fused, which keeps the margin information that
    reciprocal-rank fusion would discard. *weight* is the embedding share.
    """
    from rdkit import DataStructs

    fps, ok = _fingerprints(smarts_list)
    out = np.full((len(qidx), k), -1, dtype=np.int64)
    for r, qi in enumerate(qidx):
        cos = embn @ embn[qi]
        tan = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[qi], fps))
        sims = weight * cos + (1.0 - weight) * tan
        sims[excl[r]] = -np.inf
        sims[qi] = -np.inf
        sims[~ok] = -np.inf
        part = np.argpartition(-sims, k)[:k]
        out[r] = part[np.argsort(-sims[part])]
        if (r + 1) % 500 == 0:
            logger.info("  hybrid query %d/%d", r + 1, len(qidx))
    return out


def build_tfidf(smarts_list: list[str], which: str):
    from sklearn.feature_extraction.text import TfidfVectorizer

    if which == "rule":
        from rxn_smarts_embeddings.tokenization.smarts_tokenizer import SmartsTokenizer

        tok = SmartsTokenizer()
        analyzer = tok.tokenize
    else:
        from rxn_smarts_embeddings.tokenization.sentencepiece_tokenizer import (
            SentencePieceTokenizer,
        )

        sp = SentencePieceTokenizer("data/processed/sp_tokenizer.model")
        analyzer = sp.tokenize
    vec = TfidfVectorizer(analyzer=analyzer, lowercase=False)
    X = vec.fit_transform(smarts_list)
    # cosine == dot product once rows are L2-normalized (TfidfVectorizer does this)
    return X.tocsr()


# ---------------------------------------------------------------------------- driver


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings", default="results/final/2-extract-embeddings/medium/embeddings.npy")
    p.add_argument("--smarts", default="results/final/2-extract-embeddings/medium/smarts.txt")
    p.add_argument("--validated", default="data/processed/validated_smarts.csv")
    p.add_argument("--raw", nargs="+", default=DEFAULT_RAW)
    p.add_argument("--depths", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--n-queries", type=int, default=5000)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--methods",
        nargs="+",
        default=["pretrained", "tfidf_rule", "tfidf_sp", "fingerprint", "random"],
    )
    p.add_argument("--self-excluded-too", action="store_true",
                   help="Also report the query-only exclusion, to quantify its inflation.")
    p.add_argument("--output", default="results/final/3g-retrieval/medium.json")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rng = np.random.default_rng(args.seed)

    smarts_list = Path(args.smarts).read_text().splitlines()
    emb = np.load(args.embeddings)
    assert len(smarts_list) == len(emb), (len(smarts_list), len(emb))
    logger.info("Corpus: %d templates, %d-dim embeddings", len(emb), emb.shape[1])

    ec_map = load_ec_labels(args.raw, set(smarts_list))
    # load_ec_labels fills unannotated templates with "", not NaN
    ecs_field = np.array([ec_map.get(s, "") for s in smarts_list], dtype=object)
    groups = load_groups(args.validated, smarts_list)

    any_depth = np.array([ec_at_depth(e, 1) is not None for e in ecs_field])
    labelled = np.flatnonzero(any_depth)
    logger.info("Labelled templates: %d", len(labelled))
    n_q = min(args.n_queries, len(labelled))
    qidx = rng.choice(labelled, size=n_q, replace=False)
    qidx.sort()

    # group -> member indices, built once (a per-query scan over 361k is fatal here)
    gmap: dict[object, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        gmap[g].append(i)
    excl_group = [np.asarray(gmap[groups[q]], dtype=np.int64) for q in qidx]
    excl_self = [np.empty(0, dtype=np.int64) for _ in qidx]
    sizes = np.array([len(e) for e in excl_group])
    logger.info("Excluded group size: mean %.1f, max %d", sizes.mean(), sizes.max())

    regimes = [("group_excluded", excl_group)]
    if args.self_excluded_too:
        regimes.append(("self_excluded", excl_self))

    report = {
        "meta": {
            "embeddings": args.embeddings,
            "n_corpus": len(emb),
            "n_labelled": int(len(labelled)),
            "n_queries": int(n_q),
            "k": args.k,
            "seed": args.seed,
            "relevance": "shares the query's primary EC label at the given depth",
            "exclusion": "whole reaction group of the query (radius siblings)",
        },
        "regimes": {},
    }

    embn = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    tfidf_cache: dict[str, object] = {}

    for regime, excl in regimes:
        logger.info("=== regime: %s ===", regime)
        neigh_by_method = {}
        for method in args.methods:
            logger.info("retrieving: %s", method)
            if method == "pretrained":
                neigh_by_method[method] = _topk_dense(embn, qidx, excl, args.k)
            elif method in ("tfidf_rule", "tfidf_sp"):
                which = "rule" if method.endswith("rule") else "sp"
                if which not in tfidf_cache:
                    tfidf_cache[which] = build_tfidf(smarts_list, which)
                neigh_by_method[method] = _topk_sparse(
                    tfidf_cache[which], qidx, excl, args.k
                )
            elif method.startswith("hybrid"):
                w = float(method.split(":", 1)[1]) if ":" in method else 0.5
                neigh_by_method[method] = topk_hybrid(
                    smarts_list, embn, qidx, excl, args.k, weight=w
                )
            elif method == "fingerprint":
                neigh_by_method[method] = topk_fingerprint(
                    smarts_list, qidx, excl, args.k
                )
            elif method == "random":
                r = np.empty((len(qidx), args.k), dtype=np.int64)
                for i, q in enumerate(qidx):
                    banned = set(excl[i].tolist()) | {int(q)}
                    pick = rng.choice(len(smarts_list), size=args.k + len(banned), replace=False)
                    pick = [c for c in pick if c not in banned][: args.k]
                    r[i] = pick
                neigh_by_method[method] = r
            else:
                raise SystemExit(f"unknown method {method}")

        per_depth = {}
        for depth in args.depths:
            dl = np.array([ec_at_depth(e, depth) for e in ecs_field], dtype=object)
            qlabels = [dl[q] for q in qidx]
            per_depth[str(depth)] = {
                m: score_ranking(n, qlabels, dl, depth)
                for m, n in neigh_by_method.items()
            }
            got = sum(x is not None for x in qlabels)
            logger.info("depth %d: %d/%d queries have a label at this depth",
                        depth, got, len(qlabels))
        report["regimes"][regime] = per_depth

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("Wrote %s", out)

    for regime, per_depth in report["regimes"].items():
        print(f"\n=== {regime} ===")
        for depth, methods in per_depth.items():
            print(f"  depth {depth}")
            for m, sc in methods.items():
                if "P@1" not in sc:
                    print(f"    {m:14s} (no queries labelled at this depth)")
                    continue
                print(
                    f"    {m:14s} P@1={sc['P@1']['mean']:.3f}  P@10={sc['P@10']['mean']:.3f}"
                    f"  R@10={sc['R@10']['mean']:.3f}  MRR={sc['MRR']['mean']:.3f}"
                )


if __name__ == "__main__":
    main()

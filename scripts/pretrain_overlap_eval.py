"""Quantify how much downstream EC performance depends on the encoder having
seen the test templates during MLM pretraining (Reviewer 1, comment 3).

Pretraining used a group-aware split by reaction group, so 4,560 reaction
groups (36,316 templates) were never part of MLM training. Those give a
ready-made "unseen" arm at the unit the reviewer asked for -- entire reaction
groups, not individual templates -- with no new pretraining run.

Design (all three sets are mutually group-disjoint):

    head-train   MLM-training groups, minus seen-test   head is fit here only
    seen-test    MLM-training groups                    encoder saw these
    unseen-test  MLM-held-out groups                    encoder never saw these

seen-test is size-matched to unseen-test. The head never sees either test arm,
so the only systematic difference between them is encoder exposure.

A no-pretraining control (TF-IDF on the same splits) is required: if the
held-out groups are intrinsically harder, the pretrained model scores worse on
them even with zero exposure benefit. The exposure effect is therefore the
difference-in-differences

    (pretrained_seen - pretrained_unseen) - (tfidf_seen - tfidf_unseen)

Usage:
    python scripts/pretrain_overlap_eval.py --depths 1 2 3 \
        --embeddings results/final/2-extract-embeddings/medium/embeddings.npy \
        --output results/final/3f-pretrain-overlap/medium.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.preprocessing import StandardScaler

from rxn_smarts_embeddings.evaluation.ec_labels import load_labelled_smarts
from rxn_smarts_embeddings.evaluation.splitting import group_holdout_split
from rxn_smarts_embeddings.tokenization.smarts_tokenizer import SmartsTokenizer

logger = logging.getLogger(__name__)

RAW_FILES = [
    "data/raw/retrorules-v3.0-metanetx.csv",
    "data/raw/retrorules-v3.0-rhea.csv",
]
VALIDATED = "data/processed/validated_smarts.csv"

# Must match the published pretraining run (train_mlm_1750938.out):
# split strategy group, split seed 42, val split 0.1.
MLM_VAL_SPLIT = 0.1
MLM_SPLIT_SEED = 42


def build_sets(depth: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """Return the labelled templates tagged with set membership, plus metadata.

    Adds columns: ``row`` (index into the embedding matrix), ``group``,
    ``split`` in {head-train, seen-test, unseen-test}.
    """
    validated = pd.read_csv(VALIDATED)

    # Reproduce the MLM train/val split exactly.
    _, mlm_val_idx = group_holdout_split(
        len(validated),
        validated["reaction_group"].values,
        test_size=MLM_VAL_SPLIT,
        seed=MLM_SPLIT_SEED,
    )
    heldout_groups = set(validated["reaction_group"].values[mlm_val_idx])

    # Embeddings are row-aligned with validated_smarts.csv (verified: 361,751
    # rows, zero mismatches against the extraction's smarts.txt).
    row_of = {s: i for i, s in enumerate(validated["smarts"])}
    group_of = dict(zip(validated["smarts"], validated["reaction_group"]))

    # Full labelled set (n_samples=None -> no subsampling; we want all of it).
    labelled, _ = load_labelled_smarts(RAW_FILES, VALIDATED, depth, None, seed)
    labelled = labelled.copy()
    labelled["row"] = labelled["smarts"].map(row_of)
    labelled["group"] = labelled["smarts"].map(group_of)
    labelled = labelled.dropna(subset=["row", "group"])
    labelled["row"] = labelled["row"].astype(int)

    unseen_mask = labelled["group"].isin(heldout_groups)
    unseen = labelled[unseen_mask]
    seen_pool = labelled[~unseen_mask]

    # Size-match seen-test to unseen-test by sampling whole GROUPS, so the two
    # test arms stay group-disjoint from head-train.
    rng = np.random.default_rng(seed)
    seen_groups = seen_pool["group"].unique()
    rng.shuffle(seen_groups)
    sizes = seen_pool["group"].value_counts()
    target = len(unseen)
    picked, total = [], 0
    for g in seen_groups:
        if total >= target:
            break
        picked.append(g)
        total += int(sizes[g])
    picked = set(picked)

    labelled["split"] = np.where(
        unseen_mask,
        "unseen-test",
        np.where(labelled["group"].isin(picked), "seen-test", "head-train"),
    )

    meta = {
        "depth": depth,
        "n_heldout_groups": len(heldout_groups),
        "n_labelled": int(len(labelled)),
        "sizes": labelled["split"].value_counts().to_dict(),
    }
    return labelled, meta


def check_disjoint(labelled: pd.DataFrame) -> None:
    """The whole comparison rests on these three sets sharing no group."""
    groups = {
        name: set(part["group"])
        for name, part in labelled.groupby("split")
    }
    for a, b in (
        ("head-train", "seen-test"),
        ("head-train", "unseen-test"),
        ("seen-test", "unseen-test"),
    ):
        overlap = groups.get(a, set()) & groups.get(b, set())
        if overlap:
            raise AssertionError(
                f"{len(overlap)} reaction group(s) shared between {a} and {b} "
                "-- the comparison would be confounded by head-side leakage."
            )
    logger.info("Group-disjointness verified across head-train/seen-test/unseen-test.")


def _score(y_true, y_pred) -> dict:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def eval_embeddings(labelled: pd.DataFrame, emb: np.ndarray) -> tuple[dict, dict]:
    """Frozen pretrained embeddings + logistic regression.

    Returns (scores, predictions); predictions carry the reaction group of every
    test template so the bootstrap can resample at the group level.
    """
    tr = labelled[labelled["split"] == "head-train"]
    scaler = StandardScaler().fit(emb[tr["row"].values])
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(scaler.transform(emb[tr["row"].values]), tr["label"].values)

    out, preds = {}, {}
    for arm in ("seen-test", "unseen-test"):
        part = labelled[labelled["split"] == arm]
        pred = clf.predict(scaler.transform(emb[part["row"].values]))
        out[arm] = _score(part["label"].values, pred)
        out[arm]["per_class"] = classification_report(
            part["label"].values, pred, output_dict=True, zero_division=0
        )
        preds[arm] = {
            "y_true": part["label"].values,
            "y_pred": pred,
            "group": part["group"].values,
        }
    return out, preds


def eval_tfidf(labelled: pd.DataFrame) -> tuple[dict, dict]:
    """No-pretraining control. The vectorizer is fit on head-train ONLY --
    fitting it on the full set would leak test-set token statistics."""
    tok = SmartsTokenizer()
    tr = labelled[labelled["split"] == "head-train"]
    vec = TfidfVectorizer(
        analyzer=lambda s: tok.tokenize(s),
        sublinear_tf=True,
        lowercase=False,
    )
    Xtr = vec.fit_transform(tr["smarts"].values)
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(Xtr, tr["label"].values)

    out, preds = {}, {}
    for arm in ("seen-test", "unseen-test"):
        part = labelled[labelled["split"] == arm]
        pred = clf.predict(vec.transform(part["smarts"].values))
        out[arm] = _score(part["label"].values, pred)
        preds[arm] = {
            "y_true": part["label"].values,
            "y_pred": pred,
            "group": part["group"].values,
        }
    return out, preds


_METRIC_FN = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "f1_macro": lambda a, b: f1_score(a, b, average="macro", zero_division=0),
}


def _group_index(groups: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Map each distinct reaction group to the row positions it occupies."""
    order = np.argsort(groups, kind="stable")
    sorted_g = groups[order]
    starts = np.flatnonzero(np.r_[True, sorted_g[1:] != sorted_g[:-1]])
    members = np.split(order, starts[1:])
    return sorted_g[starts], members


def bootstrap_did(
    preds_pre: dict, preds_ctl: dict | None, n_boot: int, seed: int
) -> dict:
    """Group-level bootstrap CIs for the seen/unseen gaps and their difference.

    Templates inside one reaction group are radius-variants of the same
    reaction and are therefore strongly correlated; resampling templates
    independently would understate the interval badly. We resample whole
    reaction groups, with replacement, independently within each test arm.

    The classifier is NOT refit per replicate: this quantifies uncertainty from
    the finite test arms, which is the dominant term and the one the claim
    "no detectable exposure effect" rests on.
    """
    rng = np.random.default_rng(seed)
    arms = ("seen-test", "unseen-test")
    idx = {
        src: {a: _group_index(p[a]["group"]) for a in arms}
        for src, p in (("pre", preds_pre), ("ctl", preds_ctl))
        if p is not None
    }

    draws: dict[str, dict[str, list]] = {
        m: {"pretrained": [], "tfidf_control": [], "exposure_effect": []}
        for m in _METRIC_FN
    }
    for _ in range(n_boot):
        # One resample of groups per arm, shared by both methods, so the
        # difference-in-differences is taken on the same templates.
        picks = {}
        for a in arms:
            uniq, members = idx["pre"][a]
            chosen = rng.integers(0, len(uniq), size=len(uniq))
            picks[a] = np.concatenate([members[c] for c in chosen])

        for m, fn in _METRIC_FN.items():
            vals = {}
            for src, preds in (("pre", preds_pre), ("ctl", preds_ctl)):
                if preds is None:
                    continue
                g = {}
                for a in arms:
                    sel = picks[a]
                    g[a] = fn(preds[a]["y_true"][sel], preds[a]["y_pred"][sel])
                vals[src] = g["seen-test"] - g["unseen-test"]
            draws[m]["pretrained"].append(vals["pre"])
            if "ctl" in vals:
                draws[m]["tfidf_control"].append(vals["ctl"])
                draws[m]["exposure_effect"].append(vals["pre"] - vals["ctl"])

    out = {}
    for m, d in draws.items():
        out[m] = {}
        for k, v in d.items():
            if not v:
                continue
            arr = np.asarray(v, dtype=float)
            out[m][k] = {
                "ci_lo": float(np.percentile(arr, 2.5)),
                "ci_hi": float(np.percentile(arr, 97.5)),
                "boot_mean": float(arr.mean()),
            }
    return out


def class_balance(labelled: pd.DataFrame) -> dict:
    t = pd.crosstab(labelled["label"], labelled["split"], normalize="columns") * 100
    return t.round(2).to_dict()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument(
        "--embeddings",
        default="results/final/2-extract-embeddings/medium/embeddings.npy",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=1000,
                   help="Group-level bootstrap replicates for CIs (0 disables).")
    p.add_argument("--skip-tfidf", action="store_true",
                   help="Skip the no-pretraining control (faster, but the "
                        "exposure estimate is then confounded).")
    p.add_argument("--output", default="results/final/3f-pretrain-overlap/medium.json")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    emb = np.load(args.embeddings, mmap_mode="r")
    logger.info("Embeddings: %s", emb.shape)

    report = {"embeddings": args.embeddings, "depths": {}}
    for depth in args.depths:
        labelled, meta = build_sets(depth, args.seed)
        check_disjoint(labelled)
        logger.info("depth %d sizes: %s", depth, meta["sizes"])

        scores_pre, preds_pre = eval_embeddings(labelled, np.asarray(emb))
        entry = {
            "meta": meta,
            "class_balance_pct": class_balance(labelled),
            "pretrained": scores_pre,
        }
        preds_ctl = None
        if not args.skip_tfidf:
            scores_ctl, preds_ctl = eval_tfidf(labelled)
            entry["tfidf_control"] = scores_ctl

        # Difference-in-differences: exposure effect net of intrinsic difficulty.
        for metric in ("accuracy", "balanced_accuracy", "f1_macro"):
            d_pre = (
                entry["pretrained"]["seen-test"][metric]
                - entry["pretrained"]["unseen-test"][metric]
            )
            entry.setdefault("gap", {})[metric] = {"pretrained": d_pre}
            if not args.skip_tfidf:
                d_ctl = (
                    entry["tfidf_control"]["seen-test"][metric]
                    - entry["tfidf_control"]["unseen-test"][metric]
                )
                entry["gap"][metric]["tfidf_control"] = d_ctl
                entry["gap"][metric]["exposure_effect"] = d_pre - d_ctl

        if args.n_boot > 0:
            logger.info("Group-level bootstrap (%d replicates)...", args.n_boot)
            ci = bootstrap_did(preds_pre, preds_ctl, args.n_boot, args.seed)
            for metric, per_key in ci.items():
                for key, vals in per_key.items():
                    entry["gap"][metric].setdefault(key + "_ci", vals)
            entry["bootstrap"] = {
                "n_boot": args.n_boot,
                "resample_unit": "reaction group",
                "note": (
                    "Classifier not refit per replicate; interval reflects "
                    "finite-test-arm uncertainty only."
                ),
            }

        report["depths"][str(depth)] = entry

        print(f"\n=== depth {depth} ===")
        print(f"  sizes: {meta['sizes']}")
        for name in ("pretrained", "tfidf_control"):
            if name not in entry:
                continue
            s, u = entry[name]["seen-test"], entry[name]["unseen-test"]
            print(
                f"  {name:14s} seen acc={s['accuracy']:.4f} f1m={s['f1_macro']:.4f} "
                f"(n={s['n']}) | unseen acc={u['accuracy']:.4f} "
                f"f1m={u['f1_macro']:.4f} (n={u['n']})"
            )
        for metric in ("accuracy", "balanced_accuracy", "f1_macro"):
            g = entry["gap"][metric]
            if "exposure_effect" not in g:
                continue
            ci = g.get("exposure_effect_ci")
            band = (
                f"  95% CI [{ci['ci_lo']*100:+.2f}, {ci['ci_hi']*100:+.2f}]"
                if ci else ""
            )
            verdict = ""
            if ci:
                verdict = (
                    "  consistent with zero"
                    if ci["ci_lo"] <= 0 <= ci["ci_hi"]
                    else "  EXCLUDES zero"
                )
            print(
                f"  {metric:18s} exposure={g['exposure_effect']*100:+.2f} p.p.{band}{verdict}"
            )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()

"""Build a pretraining corpus with whole reaction groups removed (Reviewer 1, comment 3).

The reviewer asked for an evaluation in which the downstream test templates --
"preferably entire reaction groups" -- are *completely* excluded from the
pretraining corpus. The published model already excludes 4,560 reaction groups
from MLM gradient updates, but still uses them as the validation set each epoch.
This script removes them from the corpus entirely, so a model pretrained on the
output has never encountered them in any capacity.

The excluded groups are exactly the ones the published run held out, reproduced
with the same deterministic split (group_holdout_split, test_size=0.1, seed=42).
That keeps the "unseen" arm identical to the zero-compute analysis in
pretrain_overlap_eval.py, so the two results are directly comparable.

Usage:
    python scripts/make_heldout_corpus.py \
        --output data/processed/validated_smarts_heldout_excluded.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from rxn_smarts_embeddings.evaluation.splitting import group_holdout_split

logger = logging.getLogger(__name__)

# Must match the published pretraining run (train_mlm_1750938.out).
VAL_SPLIT = 0.1
SPLIT_SEED = 42


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validated", default="data/processed/validated_smarts.csv")
    p.add_argument(
        "--output", default="data/processed/validated_smarts_heldout_excluded.csv"
    )
    p.add_argument("--val-split", type=float, default=VAL_SPLIT)
    p.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    df = pd.read_csv(args.validated)
    train_idx, heldout_idx = group_holdout_split(
        len(df),
        df["reaction_group"].values,
        test_size=args.val_split,
        seed=args.split_seed,
    )
    heldout_groups = set(df["reaction_group"].values[heldout_idx])
    keep = ~df["reaction_group"].isin(heldout_groups)
    out = df[keep]

    # The whole point is that no excluded group survives, in any row.
    assert not set(out["reaction_group"]) & heldout_groups, "held-out group leaked"
    assert len(out) == len(train_idx), (len(out), len(train_idx))

    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)

    logger.info("Input corpus:      %d templates, %d groups",
                len(df), df["reaction_group"].nunique())
    logger.info("Excluded:          %d templates, %d groups",
                len(df) - len(out), len(heldout_groups))
    logger.info("Written:           %d templates, %d groups -> %s",
                len(out), out["reaction_group"].nunique(), dest)
    logger.info("These excluded groups match the published run's validation split, "
                "so the 'unseen' arm is identical to pretrain_overlap_eval.py.")


if __name__ == "__main__":
    main()

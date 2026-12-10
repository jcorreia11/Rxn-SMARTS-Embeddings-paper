"""Save a randomly initialized encoder as a checkpoint (Reviewer 1, comment 4).

The retrieval benchmark needs a random-init baseline with the architecture of the
pretrained model, which isolates the contribution of pretraining from that of the
architecture itself. train_ec_classifier.py builds such an encoder in memory and never
writes it out, and extract_embeddings.py only loads from disk, so this script produces
the missing artifact. Architecture is copied verbatim from a reference checkpoint, so
the two models differ only in whether their weights were trained.

The output is an ordinary checkpoint pair, so extract_embeddings.py and its sbatch
wrapper consume it with no modification.

Usage:
    python scripts/make_random_init_checkpoint.py \
        --reference models/smarts_transformer_20260715_110917.json \
        --output models/smarts_transformer_random_init
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

# This script only instantiates a model and writes it out, so it needs no
# parallelism. Login nodes cap per-user threads, and torch's OpenMP otherwise
# tries to spawn one thread per visible core and dies with
# "libgomp: Thread creation failed". Must precede the torch import.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import torch  # noqa: E402

from rxn_smarts_embeddings.models.smarts_transformer import (
    SmartsMLMModel,
    TransformerConfig,
)

logger = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True,
                   help="Config JSON of the pretrained model to copy the architecture from.")
    p.add_argument("--output", default="models/smarts_transformer_random_init",
                   help="Output stem; .pt and .json are written alongside each other.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = json.loads(Path(args.reference).read_text())
    model_config = TransformerConfig.from_dict(cfg["model_config"])

    torch.manual_seed(args.seed)
    model = SmartsMLMModel(model_config)

    stem = Path(args.output)
    stem.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), stem.with_suffix(".pt"))

    # Keep the reference config's shape, but do not inherit its training metadata:
    # this model was never trained, and copying losses or epoch counts would misreport it.
    out_cfg = {"model_config": cfg["model_config"],
               "provenance": {"random_init": True,
                              "reference_config": str(args.reference),
                              "seed": args.seed}}
    stem.with_suffix(".json").write_text(json.dumps(out_cfg, indent=2))

    n_param = sum(p.numel() for p in model.parameters())
    logger.info("d_model=%d layers=%d params=%s",
                model_config.d_model, model_config.num_encoder_layers, f"{n_param:,}")
    logger.info("Wrote %s and %s", stem.with_suffix(".pt"), stem.with_suffix(".json"))


if __name__ == "__main__":
    main()

# Rxn-SMARTS-Embeddings — Paper & Experiments

Experiment pipeline, HPC job scripts, and paper-statistics/figure-generation code
supporting the *Rxn-SMARTS-Embeddings* paper. This is a companion repository to the
pip-installable package, kept separate to keep that package lean.

- **Package / library**: https://github.com/jcorreia11/Rxn-SMARTS-Embeddings
- **Pretrained model weights**: https://huggingface.co/jcorreia11/Rxn-SMARTS-Embeddings
- **Dataset (corpus, tokenizer, embeddings)**: https://doi.org/10.5281/zenodo.22645328
- **Full experiment results/logs**: https://doi.org/10.5281/zenodo.22646105

## Contents

- `scripts/` — the full experiment pipeline: MLM pretraining, embedding extraction,
  pooling ablation, EC classification, similarity correlation, UMAP, nearest-neighbor
  retrieval, and the SLURM `.sbatch` job scripts used to run each stage on HPC.
- `paper/` — scripts that aggregate `results/` into the exact statistics and figures
  cited in the paper, plus their JSON outputs.
- `hpc-runbook.md` — single source of truth for reproducing the full pipeline on HPC
  (SLURM/A100), including job ordering, expected wall-clock time per phase, and
  environment setup.

## Reproducing the pipeline

See `hpc-runbook.md` for the full phase-by-phase walkthrough. It assumes the
`rxn-smarts-embeddings` package (from the main repo, `--extra all`) is installed
and the RetroRules v3.0 raw data is available.

The `.sbatch` scripts use placeholders (`<HPC_ACCOUNT>`, `<HPC_ACCOUNT_G>`,
`<HPC_ACCOUNT_X>`, `<HPC_USERNAME>`) for the HPC account/username in `--account`,
`--output`/`--error` log paths, and the working directory — replace these with your
own values before submitting.

## License

MIT — see [LICENSE](LICENSE).

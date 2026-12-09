#!/usr/bin/env bash
# Verify a token-masking ablation run used the published medium configuration.
#
# The train_mlm.sbatch defaults are NOT the published config (BATCH_SIZE=128,
# EPOCHS=40, WARMUP_STEPS=500, MAX_LENGTH=256), so a missing --export silently
# produces an invalid comparison that still looks fine. This diffs the echoed
# header of an ablation log against its matching span-masked baseline and
# allows ONLY the span parameters and the run label to differ.
#
# Usage:
#   scripts/check_ablation_config.sh <ablation.out> <baseline.out>
#
# Example:
#   scripts/check_ablation_config.sh \
#     results/final/1-train-mlm/medium-tokenmask-seed42/train_mlm_*.out \
#     results/final/1-train-mlm/medium/train_mlm_1750938.out
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 <ablation.out> <baseline.out>" >&2
    exit 2
fi
ablation="$1"
baseline="$2"
for f in "$ablation" "$baseline"; do
    [[ -r "$f" ]] || { echo "cannot read: $f" >&2; exit 2; }
done

# Fields that MUST match between the two runs.
fields=(
    "Max length" "d_model" "nhead" "Layers" "FFN dim" "Dropout"
    "Learning rate" "Batch size" "Epochs" "Mask prob" "Val split"
    "Warmup steps" "Max grad norm" "Split strategy" "Split seed"
)
# Fields expected to differ: Mean span, Max span, Model size, Seed, Run ID.

value_of() {
    # First match wins; strip the label and surrounding whitespace.
    grep -m1 -F "$1:" "$2" 2>/dev/null | sed "s/^.*$1:[[:space:]]*//" | sed 's/[[:space:]]*$//'
}

fail=0
printf '%-16s %-24s %-24s\n' "FIELD" "ABLATION" "BASELINE"
printf '%.0s-' {1..66}; echo
for f in "${fields[@]}"; do
    a=$(value_of "$f" "$ablation")
    b=$(value_of "$f" "$baseline")
    if [[ -z "$a" || -z "$b" ]]; then
        printf '%-16s %-24s %-24s  MISSING\n' "$f" "${a:-<none>}" "${b:-<none>}"
        fail=1
    elif [[ "$a" != "$b" ]]; then
        printf '%-16s %-24s %-24s  MISMATCH\n' "$f" "$a" "$b"
        fail=1
    else
        printf '%-16s %-24s %-24s  ok\n' "$f" "$a" "$b"
    fi
done

echo
# Span parameters must differ in the expected direction.
ms_a=$(value_of "Mean span" "$ablation")
ms_b=$(value_of "Mean span" "$baseline")
xs_a=$(value_of "Max span" "$ablation")
echo "Mean span:  ablation=$ms_a  baseline=$ms_b"
echo "Max span:   ablation=$xs_a"
if [[ "$ms_a" != "1.0" && "$ms_a" != "1" ]]; then
    echo "ERROR: ablation Mean span is '$ms_a', expected 1.0 (independent token masking)" >&2
    fail=1
fi
if [[ "$ms_b" == "1.0" || "$ms_b" == "1" ]]; then
    echo "ERROR: baseline Mean span is '$ms_b' — that is not the span-masked run" >&2
    fail=1
fi

# Seeds must match pairwise, so the comparison is seed-matched.
sd_a=$(value_of "Seed" "$ablation")
sd_b=$(value_of "Seed" "$baseline")
echo "Seed:       ablation=$sd_a  baseline=$sd_b"
if [[ "$sd_a" != "$sd_b" ]]; then
    echo "ERROR: seeds differ ($sd_a vs $sd_b) — pair each ablation run with its own seed" >&2
    fail=1
fi

echo
if [[ $fail -eq 0 ]]; then
    echo "PASS: single-variable comparison (span parameters only), seed-matched."
else
    echo "FAIL: configuration does not isolate the masking scheme. Do not report this run."
fi
exit $fail

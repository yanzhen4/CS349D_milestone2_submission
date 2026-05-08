#!/usr/bin/env bash
# Milestone-2 paged + torch.compile MMLU accuracy. Output: experiments/results/accuracy-paged-compile-8B-<ts>.json
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash experiments/run_all.sh paged-compile accuracy

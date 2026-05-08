#!/usr/bin/env bash
# Milestone-2 paged MMLU accuracy (no torch.compile). Output: experiments/results/accuracy-paged-8B-<ts>.json
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash experiments/run_all.sh paged accuracy

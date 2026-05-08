#!/usr/bin/env bash
# Milestone-1 batched MMLU accuracy. Output: experiments/results/accuracy-batched-8B-<ts>.json
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash experiments/run_all.sh batched accuracy

#!/usr/bin/env bash
# Milestone-2 paged throughput (no torch.compile). Output: experiments/results/paged-8B-<ts>.json
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash experiments/run_all.sh paged throughput

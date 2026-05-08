#!/usr/bin/env bash
# Milestone-2 paged + torch.compile throughput. Output: experiments/results/paged-compile-8B-<ts>.json
# Compile cost is amortized by the bench's --warmup-requests (default 8).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash experiments/run_all.sh paged-compile throughput

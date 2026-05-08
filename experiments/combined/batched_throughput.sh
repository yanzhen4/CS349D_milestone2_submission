#!/usr/bin/env bash
# Milestone-1 batched throughput. Output: experiments/results/batched-8B-<ts>.json
# Sets expandable_segments to avoid OOM at conc=16 on the L4.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash experiments/run_all.sh batched throughput

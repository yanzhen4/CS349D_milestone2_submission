#!/usr/bin/env bash
# Page-size sweep at 512 (pair with paged_compile_throughput.sh at default 256).
# Output: experiments/results/paged-compile-8B-page512-<ts>.json
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash experiments/run_all.sh paged-page512 throughput

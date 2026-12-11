#!/usr/bin/env bash
# Resource-aware safe default. Never start both heavy 20req/s learners on 4GiB.
# Run the explicit parallel version only on a dedicated >=8GiB host.
set -euo pipefail
exec python "$(dirname "$0")/run_official_acceptance_sequential.py" "$@"

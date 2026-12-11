#!/usr/bin/env bash
# Compatibility wrapper; supply explicit build/compiler options to the root entry.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$PROJECT_ROOT"
exec "${PYTHON:-python}" -B -m scripts.native_7200s prepare "$@"

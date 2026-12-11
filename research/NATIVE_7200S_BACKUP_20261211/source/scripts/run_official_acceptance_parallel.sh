#!/usr/bin/env bash
# Historical automatic 168/336-GS budget is intentionally not forwarded.
printf '%s\n' 'Historical automatic acceptance launcher retired; no training started.' >&2
printf '%s\n' 'Review the budget before using python -m edge_joint.native7200.validation.run_official_acceptance_sequential --help' >&2
printf '%s\n' 'Original source: dfc62bfc9aa5112c3a460d3a1faef49582043aed' >&2
exit 2

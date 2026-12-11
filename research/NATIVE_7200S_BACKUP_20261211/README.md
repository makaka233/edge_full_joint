# 7200-second native simulation rebuild — source-only research backup (2026-12-11)

**STATUS: RESEARCH BACKUP ONLY — NOT VERIFIED / NOT ACCEPTED.**

This branch preserves the latest self-contained engineering candidate without modifying historical commits or existing experiment branches. The complete original archive is [EDGE_JOINT_7200S_NATIVE_REBUILD_20261211.zip](EDGE_JOINT_7200S_NATIVE_REBUILD_20261211.zip) (622,522 bytes; SHA256 in [SHA256SUMS.txt](SHA256SUMS.txt)). The [source/](source/) folder exposes the 76 non-evidence text files for browsing, including C++20 physics, Python D/S/T integration, tests, configuration, build scripts, protocol documents and formal acceptance gates. Source evidence files, binary trace fixtures and raw plots/logs are preserved in the ZIP.

**Not a release:** The archived strict release gate is **BLOCKED**. Independent seven-category original Python P9 event-level parity and full-load (20 req/s) two-seed 168/336 GS training acceptance remain incomplete. Archived short-run results and lower-load or synthetic tests must not be represented as full acceptance or D/T convergence.

**Provenance:** Implementation/reference P9/P7/P8 commit `733dbbc77d8e392e33808456efd1ed0297ab64df`; earlier historical research snapshot `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`. This backup is based on the former. The archive includes **no model weights**.

**Reproduce:** Extract the ZIP, use `bash run.sh prepare` and `bash run.sh check`, then execute the registered acceptance scripts. Read [source/REBUILD_VALIDATION_REPORT.md](source/REBUILD_VALIDATION_REPORT.md) and [source/docs/CURRENT_VERIFIED_SCOPE_AND_BLOCKERS.md](source/docs/CURRENT_VERIFIED_SCOPE_AND_BLOCKERS.md) first. Check SHA256 before extraction. Do not present this branch as `simulation-core-rebuild-verified`.

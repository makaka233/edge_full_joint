# Experiment layout and versioning

- Use the project's existing main program and a single established source checkout for every round. Keep code changes in the existing source modules. Use Git branches and commits to identify versions.
- Put the single-file handoff for each round at `research/<EXPERIMENT_ID>/AI_RESEARCH_REVIEW.md`, for example `research/EXP019/AI_RESEARCH_REVIEW.md`. Keep that round's protocol and reproduction notes in the same research folder.
- Write run results and intermediate files beneath the project's shared `runs/results/<EXPERIMENT_ID>/` directory. This includes logs, checkpoints, smoke evidence, evaluation outputs and figures. Distinguish seeds and reruns by filename within that directory.
- Publish researched code, configuration, scripts, documentation and handoff changes to GitHub with the round identifier. Record the commit SHA with the run and in the handoff. Keep raw run files in the designated results directory and link to the evidence from the handoff.
- Run experiments from the main project root. New rounds use the same source checkout and directory layout.
- Before reorganizing old files, inventory their Git status and find code, test and documentation references. Verify a remote recovery point first, keep required regression inputs in `tests/fixtures/`, and record legacy moves in the existing archive index.

## Agent-D research continuity

- For the independent Agent-D study, start with [open work](research/AGENTD_BACKLOG.md), the latest entries in the [execution log](research/AGENTD_EXECUTION_LOG.md), and the linked round handoff. Earlier plans and unchecked items in `toodo.md` belong to their original rounds.
- Design Agent-D independently from the current physical requirements. Keep retired implementations, old results, checkpoints and archived run settings out of new design and training. Physical fixtures are for simulator regression only.
- Record material decisions, reversals, work performed and evidence in the log. Keep the same task IDs in the backlog, update the next discussion point at handoff, and distinguish proposals, mechanism checks and actual training from scratch.

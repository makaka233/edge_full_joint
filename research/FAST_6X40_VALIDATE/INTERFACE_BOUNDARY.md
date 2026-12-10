# Admission audit: whole-cycle exogenous burst checks and native D feature bridge

This changes **only** opt-in diagnostic modules and adds no new network or loss.

**Why:** the previous six short windows could miss all events in an unselected
time block. This new full-tape screen scans 180 forty-second bins, checking
global arrival/work outliers, region–service concentration, and necessary
CPU capacity under an executed 28x32 matrix. No simulated resource event or
additional physical GS is needed for this preflight. An unverified learned
or stateful S policy forces full-physics validation rather than pretending
the frozen heuristic results generalize.

The detection threshold is a conservative engineering screening heuristic,
not a statistical error bound nor a proof that every nonflagged case is safe.
Outlier data remains physically real and cannot be deleted or capped.
All flags are kept as **reasons for accurate fallback**, not CPU hard masks.

Native D uses `DirectMatrixPolicy.features` (28x32x39). The optional
observation bridge takes previous-GS node/service request rates plus the
**real** connected UserPlan forecast summary20. It refuses missing plans and
unreliable macro states. T's original 74 features require detailed physical
resource/cohort information, so its bridge explicitly refuses to invent data.
No fake score provenance is passed through P8's P4-only credit gate.

Training status: **NOT AUTHORIZED**, because only normal frozen-S short-window
reward accuracy is shown in earlier experiments. There is no supported
same-source D/T 74-feature training pipeline, or physical successor guarantee
for arbitrary learned-S policy and persistent deployment preparation.

Next step after passing this structural check is to connect a guarded,
separate fast-approximate learner with a registered new observation contract,
then validate actual learning updates against independent P4 tests. Do not
replace the original P9 exact learner's reward source.

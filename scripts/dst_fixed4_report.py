"""Read-only analysis of the two fixed4 jobs and the six historical references."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from scripts.dst_fixed4 import ARCHIVE, MODEL_SHA, ROOT, archived, history, mature, require, write


FIELDS = ("requests", "completed", "task_e2e", "task_penalized", "p95", "p99", "censored", "dropped",
          "terminal", "severe", "worst_reward", "holding", "initial", "switch", "total", "redeploy", "changes",
          "reward_sum", "cpu_peak", "link_peak")
PLOT_KEYS = {"reward": ("reward_raw", "raw_reward"), "complete": ("e2e_completed", "completed_e2e"),
             "penalty": ("e2e_penalized", "penalized_e2e"), "p99": ("p99", "p99"),
             "holding": ("holding_cost", "holding"), "switch": ("switch_cost", "switch")}


def metrics(source):
    return {k: source.get(k) for k in FIELDS}


def sensitivity(learned, reference):
    difference = (learned["task_penalized"] - reference["task_penalized"]) * 1000
    thresholds = {"0ms": 0., "5ms": 5., "10ms": 10., "1pct": 10 * reference["task_penalized"]}
    return dict(penalized_delta_ms=difference,
                completed_delta_ms=(learned["task_e2e"] - reference["task_e2e"]) * 1000,
                switching_cost_delta=learned["switch"] - reference["switch"],
                thresholds={k: dict(threshold_ms=v, within=difference <= v) for k, v in thresholds.items()})


def plot(seed, series):
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, layout="constrained")
    labels = ("Original reward", "Mean completed E2E (ms)", "Mean penalized E2E (ms)", "P99 penalized E2E (ms)",
              "RAM/SSD holding cost", "Switching cost (includes GS1 installation)")
    colors = dict(fixed2="#2363a2", fixed4="#bb591a", learned="#387641", KEEP="#5a4e77")
    for ax, (key, label) in zip(axes.flat, zip(PLOT_KEYS, labels, strict=True), strict=True):
        for name, rows in series.items():
            values = rows[key]
            if key in ("complete", "penalty", "p99"):
                values = [1000 * value if value is not None else float("nan") for value in values]
            ax.plot(rows["gs"], values, label=name, lw=1.1, color=colors[name])
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Decision period (GS)")
    axes[0, 0].legend(loc="best", ncol=2)
    fig.suptitle(f"Stable demand | seed {seed} | paired frozen D/S")
    fig.savefig(ROOT / f"seed{seed}.reward-e2e-cost.png", dpi=165)
    plt.close(fig)


def report():
    completion = mature.read(ROOT / "completion.json")
    require(completion["attempted"] == completion["completed"] == 336, "Two completed fixed4 evaluations are required")
    kept = archived("physical_light_evidence")["records"]
    kept_series = archived("physical_raw_series")
    comparison, raw_series = {}, {}
    for seed in MODEL_SHA:
        path = ROOT / f"test.0.seed{seed}.fixed4.json"
        require(mature.sha(path) == completion["result_sha256"][str(seed)], "Result changed since completion")
        new = mature.read(path)
        _, old = history(seed)
        name = f"D0_KEEP_S.{seed}"
        all_metrics = {k: metrics(source) for k, source in {
            "fixed2": old["2h"]["metrics"], "fixed4": new["metrics"],
            "learned": old["last"]["metrics"], "KEEP": kept[name]["metrics"]}.items()}
        # KEEP's archive omits the drop field. Every original request completed within deadline.
        keep = all_metrics["KEEP"]
        if keep["dropped"] is None and keep["requests"] == keep["completed"] and keep["censored"] == 0:
            keep["dropped"] = 0
        require(new["state_digest_before"] == new["state_digest_after"], "Frozen learning state drifted")
        comparison[str(seed)] = dict(metrics=all_metrics,
            learned_relative_to={key: sensitivity(all_metrics["learned"], all_metrics[key]) for key in ("fixed2", "fixed4")},
            physical_seconds=new["seconds"], counts=new["counts_after"],
            metrics_source=dict(KEEP=f"EXP122 {ARCHIVE} {name}", fixed4=path.as_posix(),
                                fixed2="EXP115 test.0.2h", learned="EXP115 test.0.last"),
            max_conservation=max(r["tail_end_conservation_error"] for r in new["rows"]),
            max_capacity_error=max(r["tail_end_capacity_error"] for r in new["rows"]))
        series = {}
        for k, rows in {"fixed2": old["2h"]["rows"], "fixed4": new["rows"],
                        "learned": old["last"]["rows"], "KEEP": kept_series[name]["rows"]}.items():
            gs = [r["period"] for r in rows]
            require(gs == list(range(1, 169)), "Incomplete series")
            series[k] = dict(gs=gs, **{out: [r[keys[int(k == "KEEP")]] for r in rows]
                                      for out, keys in PLOT_KEYS.items()})
        raw_series[str(seed)] = series
        plot(seed, series)
    write(ROOT / "comparison.json", dict(completion=completion, cases=comparison))
    write(ROOT / "raw_plot_series.json", raw_series)

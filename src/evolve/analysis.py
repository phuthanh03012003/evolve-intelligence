"""Reproduce performance summaries and planner replays from a verified snapshot."""

from collections import Counter, defaultdict
import csv
from io import StringIO
from pathlib import Path
from statistics import median

from .config import CandidateConfig, ExperimentSpec
from .domain import WorkloadSpec
from .search import make_planner
from .snapshot import new_directory, read_snapshot

RANDOM_SEEDS = (7, 19, 37)
PLANNERS = ("random", "heuristic", "exhaustive")


def configuration_summaries(trials: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in trials:
        key = tuple(row[field] for field in (
            "environment_id", "source_sha256", "size", "input_seed", "workload_id",
            "loop_order", "tile_size", "optimization",
        ))
        groups[key].append(row)
    summary = []
    for (env, source, size, seed, workload_id, order, tile, opt), rows in sorted(
        groups.items(), key=lambda entry: (entry[0][0], int(entry[0][2]), int(entry[0][3]), entry[0][4:])
    ):
        status = Counter(row["status"] for row in rows)
        targets = [float(row["objective_ns"]) for row in rows if row["objective_ns"]]
        relative_iqrs = [100 * float(row["iqr_ns"]) / float(row["median_ns"])
                         for row in rows if row["iqr_ns"] and row["objective_ns"]]
        summary.append({
            "environment_id": env, "source_sha256": source, "workload_id": workload_id,
            "size": size, "input_seed": seed,
            "loop_order": order,
            "tile_size": tile, "optimization": opt, "trials": len(rows),
            "samples": sum(int(row["samples"]) for row in rows),
            "failed": sum(count for state, count in status.items() if state != "VALID"),
            "unrankable": len(rows) - len(targets),
            "statuses": ";".join(f"{state}={count}" for state, count in sorted(status.items())),
            "median_of_trial_medians_ns": median(targets) if targets else None,
            "median_iqr_pct": median(relative_iqrs) if relative_iqrs else None,
        })
    return summary


def matched_effects(trials: list[dict]) -> list[dict]:
    groups = defaultdict(lambda: defaultdict(list))
    for row in trials:
        if row["objective_ns"]:
            context = (row["environment_id"], row["source_sha256"], row["workload_id"], row["size"],
                       row["reference_flags"])
            config = (row["loop_order"], row["tile_size"], row["optimization"])
            groups[context][config].append(float(row["objective_ns"]))

    ratios = defaultdict(list)
    for (env, source, _, size, _), configs in groups.items():
        for order, tile, opt in configs:
            comparisons = []
            if order != "ijk" and not tile:
                comparisons.append(("loop order", order, "ijk", ("ijk", tile, opt)))
            if tile:
                comparisons.append(("tile size", tile, "untiled", (order, "", opt)))
            if opt == "-O3":
                comparisons.append(("optimization", opt, "-O2", (order, tile, "-O2")))
            for feature, setting, reference, baseline in comparisons:
                if baseline in configs:
                    ratio = median(configs[baseline]) / median(configs[order, tile, opt])
                    ratios[env, source, size, feature, setting, reference].append(ratio)

    return [dict(environment_id=env, source_sha256=source, size=size, feature=feature,
                 setting=setting, reference=reference, matched_pairs=len(values),
                 median_speedup=median(values))
            for (env, source, size, feature, setting, reference), values in sorted(
                ratios.items(), key=lambda entry: (entry[0][0], int(entry[0][2]), entry[0][3:]))]


def replay_convergence(manifest: dict, trials: list[dict]) -> list[dict]:
    histories = defaultdict(dict)
    for row in trials:
        if row["phase"] == "selection":
            histories[row["session_id"]][row["config_id"]] = row

    convergence = []
    for session_id in manifest["session_ids"]:
        session = manifest["sessions"][session_id]
        if not session["exhaustive_complete"]:
            continue
        spec = ExperimentSpec(
            WorkloadSpec(**session["spec"]["workload"]),
            tuple(CandidateConfig(**item) for item in session["spec"]["candidates"]),
        )
        history = histories[session_id]
        if history.keys() != {candidate.config_id for candidate in spec.candidates}:
            raise ValueError(f"incomplete exhaustive history: {session_id}")
        targets = [float(row["objective_ns"]) for row in history.values() if row["objective_ns"]]
        if not targets:
            continue
        oracle = min(targets)
        for name in PLANNERS:
            for seed in RANDOM_SEEDS if name == "random" else (None,):
                planner = make_planner(name, spec, seed if seed is not None else 0)
                best = None
                for attempt in range(1, len(history) + 1):
                    candidate = planner.ask()
                    row = history[candidate.config_id]
                    if row["objective_ns"]:
                        observation = float(row["objective_ns"])
                        best = observation if best is None else min(best, observation)
                    convergence.append({
                        "session_id": session_id, "environment_id": row["environment_id"],
                        "size": row["size"], "input_seed": row["input_seed"],
                        "planner": name, "planner_seed": seed, "attempt": attempt,
                        "config_id": candidate.config_id, "status": row["status"],
                        "best_so_far_ns": best, "observed_best_ns": oracle,
                        "pct_above_observed_best": None if best is None else 100 * (best / oracle - 1),
                    })
    return convergence


def save_table(path: Path, rows: list[dict], fields: tuple[str, ...] = ()) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]) if rows else fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_figures(output: Path, manifest: dict, trials: list[dict],
                 measurements: list[dict], convergence: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    def save_svg(figure, filename):
        stream = StringIO()
        figure.savefig(stream, format="svg", metadata={"Date": None})
        clean_svg = "\n".join(line.rstrip() for line in stream.getvalue().splitlines())
        (output / filename).write_text(clean_svg + "\n", encoding="utf-8")
        plt.close(figure)

    with plt.rc_context({"svg.hashsalt": "evolve-phase1", "svg.fonttype": "none"}):
        workloads = {session_id: session["spec"]["workload"]
                     for session_id, session in manifest["sessions"].items()}
        cohort = {
            row["trial_id"]: (row["environment_id"], int(row["size"]),
                              workloads[row["session_id"]]["warmups"],
                              workloads[row["session_id"]]["repeats"])
            for row in trials if row["status"] == "VALID"
        }
        timings = defaultdict(list)
        for sample in measurements:
            runtime = int(sample["runtime_ns"])
            if runtime > 0 and sample["trial_id"] in cohort:
                timings[cohort[sample["trial_id"]]].append(runtime / 1e6)
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        if timings:
            keys = sorted(timings)
            mixed_protocols = len({key[2:] for key in keys}) > 1
            labels = []
            for env, size, warmups, repeats in keys:
                label = str(size)
                if len(manifest["environments"]) > 1:
                    label += f"\n{env[:8]}"
                if mixed_protocols:
                    label += f"\n{warmups} warm / {repeats} timed"
                labels.append(label)
            ax.boxplot([timings[key] for key in keys], tick_labels=labels, patch_artist=True,
                       boxprops={"facecolor": "#dbebf6", "edgecolor": "#245b83"},
                       medianprops={"color": "#193853", "linewidth": 1.7})
            ax.set_yscale("log")
        else:
            ax.text(0.5, 0.5, "No positive timing samples", ha="center", transform=ax.transAxes)
        ax.set(title="Kernel time across tested configurations",
               xlabel="Matrix size (environment ID shown for multiple hosts)", ylabel="Runtime (ms)")
        ax.grid(axis="y", alpha=.25)
        save_svg(fig, "runtime-distributions.svg")

        gaps = defaultdict(list)
        for row in convergence:
            if row["pct_above_observed_best"] is not None:
                gaps[row["planner"], row["attempt"]].append(row["pct_above_observed_best"])
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for name, color, linestyle in zip(PLANNERS, ("#145e8a", "#a25400", "#484d65"),
                                          ("-", "--", ":")):
            line = sorted((attempt, median(values)) for (planner, attempt), values in gaps.items()
                          if planner == name)
            if line:
                attempts, medians = zip(*line)
                ax.step(attempts, medians, where="post", label=name.capitalize(),
                        color=color, linestyle=linestyle, linewidth=2)
        ax.set(title="Best-so-far runtime in offline planner replay",
               xlabel="Attempted candidate evaluations", ylabel="% above observed best (median)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.25)
        if gaps:
            ax.legend()
        else:
            ax.text(0.5, 0.5, "No rankable exhaustive sessions", ha="center", transform=ax.transAxes)
        save_svg(fig, "convergence.svg")


def write_report(output: Path, manifest: dict, trials: list[dict], measurements: list[dict],
                 summary: list[dict], effects: list[dict], convergence: list[dict]) -> None:
    sizes = sorted({int(row["size"]) for row in trials})
    seeds = sorted({int(row["input_seed"]) for row in trials})
    statuses = Counter(row["status"] for row in trials)
    replayed = {row["session_id"] for row in convergence}
    report = [
        "# Phase 1 benchmark analysis",
        "",
        f"Snapshot ID: `{manifest['snapshot_id']}`",
        "",
        f"The snapshot covers {len(manifest['session_ids'])} sessions, {len(trials)} trials, "
        f"{len(measurements)} timed repetitions and {len(manifest['environments'])} environment(s). "
        f"Matrix sizes: {', '.join(map(str, sizes))}. Input seeds: {', '.join(map(str, seeds))}.",
        "",
        "## Runtime and variability",
        "",
        "![Runtime distributions](runtime-distributions.svg)",
        "",
        "The distribution plot uses positive raw times from valid trials, on a log axis. "
        "It pools configurations within each size, environment, and timing protocol. The configuration table keeps "
        "workload IDs, loop orders, tile sizes and compiler levels separate.",
        "",
        "| Environment | Workload | Size / seed | Warm-ups / repeats | Trials | Timings | Failed "
        "| Unrankable | Median within-trial IQR / median |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    workloads = {row["workload_id"]: manifest["sessions"][row["session_id"]]["spec"]["workload"]
                 for row in trials}
    by_workload = defaultdict(list)
    for row in summary:
        key = (row["environment_id"], int(row["size"]), int(row["input_seed"]), row["workload_id"])
        by_workload[key].append(row)
    for (env, size, seed, workload_id), rows in sorted(by_workload.items()):
        workload = workloads[workload_id]
        spread = [row["median_iqr_pct"] for row in rows if row["median_iqr_pct"] is not None]
        spread_label = f"{median(spread):.1f}%" if spread else "unavailable"
        counts = [sum(row[key] for row in rows) for key in ("trials", "samples", "failed", "unrankable")]
        report.append(
            f"| `{env[:8]}` | `{workload_id[:8]}` | {size} / {seed} | "
            f"{workload['warmups']} / {workload['repeats']} | "
            + " | ".join(map(str, counts)) + f" | {spread_label} |"
        )
    report += [
        "",
        "Statuses: " + (", ".join(f"{key} {count}" for key, count in sorted(statuses.items())) or "none"),
        "",
        "See [configuration summaries](configuration-summary.csv) for the per-configuration counts "
        "and variability. IQR uses inclusive quartiles within each trial. The table above takes the "
        "median of the per-configuration relative IQR summaries.",
        "",
        "## Matched configuration effects",
        "",
        "Each ratio divides a reference setting's median by the compared setting's median. "
        "Pairs fix workload, environment, source, reference flags and the other configuration fields. "
        "The rows summarize available matched pairs and are descriptive.",
        "",
        "| Environment | Size | Feature | Setting | Reference | Pairs | Median ratio |",
        "| --- | ---: | --- | --- | --- | ---: | ---: |",
    ]
    report.extend(
        f"| `{row['environment_id'][:8]}` | {row['size']} | {row['feature']} | "
        f"`{row['setting']}` | `{row['reference']}` | {row['matched_pairs']} | "
        f"{row['median_speedup']:.2f}× |"
        for row in effects
    )
    report += [
        "",
        "## Search convergence",
        "",
        "![Planner replay](convergence.svg)",
        "",
        f"The replay uses {len(replayed)} exhaustive sessions with at least one rankable trial. "
        f"Random planner seeds: {', '.join(map(str, RANDOM_SEEDS))}. Heuristic and exhaustive "
        "orders are deterministic. Each attempt reuses the recorded result for the proposed "
        "configuration, including failed attempts. The curve shows the median percentage above the "
        "best measured configuration in each session. Attempts before a rankable result are absent "
        "from the plotted aggregate. See [per-attempt replay](convergence.csv) for the complete histories.",
        "",
        "## Phase 2 split and limits",
        "",
    ]
    if len(sizes) >= 2:
        report.append(
            f"For the held-out-size experiment, reserve all rows at **{sizes[-1]}** for the final test. "
            f"Use sizes **{', '.join(map(str, sizes[:-1]))}** for development. Keep all repetitions "
            "and input seeds for a size together. Collect additional development sizes before "
            "tuning model hyperparameters.")
    else:
        report.append("Collect additional sizes before running a held-out-size evaluation.")
    report += [
        "",
        "Start with matrix size, loop order, tile size and compiler optimization as features. "
        "Use the measured trial median as the target. Compare candidate ranking against a "
        "fixed heuristic and seeded random search at equal attempt caps.",
        "",
        "This is an exploratory CPU snapshot. Compiler and hardware coverage are limited. "
        "The fixed collection order and one-pass trials leave cache, thermal, and background-load "
        "effects uncontrolled. Offline replay shares one observed table across planners and does "
        "not measure live search overhead or fresh timing variability. Reconfirm finalists on real runs.",
    ]
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def analyze(snapshot: Path, destination: Path) -> None:
    manifest, all_trials, raw = read_snapshot(snapshot)
    trials = [row for row in all_trials if row["phase"] == "selection"]
    trial_ids = {row["trial_id"] for row in trials}
    measurements = [row for row in raw if row["trial_id"] in trial_ids]
    summary = configuration_summaries(trials)
    effects = matched_effects(trials)
    convergence = replay_convergence(manifest, trials)
    with new_directory(destination) as output:
        save_table(output / "configuration-summary.csv", summary)
        save_table(output / "matched-effects.csv", effects)
        save_table(output / "convergence.csv", convergence)
        save_figures(output, manifest, trials, measurements, convergence)
        write_report(output, manifest, trials, measurements, summary, effects, convergence)

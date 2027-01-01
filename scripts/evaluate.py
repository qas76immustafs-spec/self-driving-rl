"""Compare the trained agent with the best hand-tuned baseline.

    python scripts/evaluate.py

The baseline's settings are grid-searched on the validation tracks, then
both drivers are scored on 100 test tracks neither has ever seen.
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drivelearn.env import DT  # noqa: E402
from drivelearn.policies import EVAL_SEEDS, NumpyPolicy, WallFollower, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VAL_SEEDS = list(range(900_000, 900_030))


def tune_baseline():
    best, best_score = None, None
    grid = itertools.product([2, 3, 4, 6, 8, 12], [0.5, 0.6, 0.7, 0.8],
                             [0.25, 0.35, 0.45], [0.0, 0.2, 0.5], [-1.0, -0.6])
    for gain, fast, slow, coast, brake in grid:
        if slow >= fast:
            continue
        wf = WallFollower(gain, fast, slow, coast, brake)
        s = evaluate(wf, VAL_SEEDS, n_envs=30)
        score = (s["finish_rate"], -(s["mean_steps_finished"] or 1e9))
        if best_score is None or score > best_score:
            best, best_score = wf, score
    return best


def row(name, s):
    secs = s["mean_steps_finished"] * DT if s["mean_steps_finished"] else float("nan")
    return (f"| {name} | {s['finish_rate']:.0%} | {s['crash_rate']:.0%} | "
            f"{s['one_lap_rate']:.0%} | {secs:.1f} s |")


def main():
    baseline = tune_baseline()
    base = evaluate(baseline, EVAL_SEEDS)
    agent = evaluate(NumpyPolicy.from_json(ROOT / "docs" / "policies" / "best.json"), EVAL_SEEDS)
    # lap time compared only on tracks that both drivers finished
    both = [(a, b) for a, b in zip(agent["results"], base["results"]) if a["finished"] and b["finished"]]
    speedup = 1 - sum(a["steps"] for a, _ in both) / sum(b["steps"] for _, b in both) if both else None
    out = {"baseline_params": baseline.params(), "baseline": base, "agent": agent,
           "tracks_both_finished": len(both), "time_saved_on_common_tracks": speedup}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "eval.json").write_text(json.dumps(out, indent=1))
    table = "\n".join([
        "| Driver | Finished 2 laps | Crashed | Finished 1 lap | Avg time for 2 laps |",
        "|---|---|---|---|---|",
        row("Hand-tuned controller", base),
        row("PPO agent (this repo)", agent),
    ])
    (ROOT / "results" / "eval_table.md").write_text(table + "\n")
    print(table)
    print("baseline params:", baseline.params())
    if speedup is not None:
        print(f"on the {len(both)} tracks both finished, the agent is {speedup:.1%} faster")


if __name__ == "__main__":
    main()

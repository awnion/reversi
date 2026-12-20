#!/usr/bin/env python3
"""Game-agnostic move-loss and skill-profile reporter.

Reads one or more JSONL evaluation files produced by an engine move-loss
evaluator (each line containing at least: `phase`, `exact_ref`, `engine_exact`,
`unit`, `loss`, `is_best`, `wld_blunder`, and optionally `engine_depth`,
`engine_ms`) and prints a summary table broken down by phase.

Positions already solved exactly by the engine (`engine_exact == true`) are
reported separately from unsolved positions, and any non-zero loss on an
exactly solved position with an exact reference is flagged as a correctness
failure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    losses = [float(r["loss"]) for r in rows]
    mean_loss = sum(losses) / n
    var = sum((x - mean_loss) ** 2 for x in losses) / max(1, n - 1) if n > 1 else 0.0
    se_loss = math.sqrt(var / n)
    best_pct = 100.0 * sum(1 for r in rows if r["is_best"]) / n
    blunder_pct = 100.0 * sum(1 for r in rows if r["wld_blunder"]) / n
    mean_depth = sum(float(r.get("engine_depth", 0.0)) for r in rows) / n
    mean_ms = sum(float(r.get("engine_ms", 0.0)) for r in rows) / n
    max_loss = max(losses)
    unit = rows[0].get("unit", "score")
    return {
        "n": n,
        "unit": unit,
        "mean_loss": mean_loss,
        "se_loss": se_loss,
        "max_loss": max_loss,
        "best_pct": best_pct,
        "blunder_pct": blunder_pct,
        "mean_depth": mean_depth,
        "mean_ms": mean_ms,
    }


def print_table(title: str, groups: list[tuple[str, list[dict[str, Any]]]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'phase':<22} {'n':>5} {'mean_loss':>13} {'best%':>7} {'res_chg%':>9} "
        f"{'depth':>6} {'ms':>7} {'unit':<10}"
    )
    print("-" * 86)
    all_rows: list[dict[str, Any]] = []
    for label, rows in groups:
        if not rows:
            continue
        all_rows.extend(rows)
        s = summarize(rows)
        loss_str = f"{s['mean_loss']:.3f}±{s['se_loss']:.3f}"
        print(
            f"{label:<22} {s['n']:>5} {loss_str:>13} {s['best_pct']:>6.1f}% "
            f"{s['blunder_pct']:>8.2f}% {s['mean_depth']:>6.2f} {s['mean_ms']:>7.1f} {s['unit']:<10}"
        )
    if len(groups) > 1 and all_rows:
        s = summarize(all_rows)
        loss_str = f"{s['mean_loss']:.3f}±{s['se_loss']:.3f}"
        print("-" * 86)
        print(
            f"{'ALL':<22} {s['n']:>5} {loss_str:>13} {s['best_pct']:>6.1f}% "
            f"{s['blunder_pct']:>8.2f}% {s['mean_depth']:>6.2f} {s['mean_ms']:>7.1f} {s['unit']:<10}"
        )


def report_file(path: Path, json_out: bool) -> int:
    rows: list[dict[str, Any]] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        print(f"Empty file: {path}", file=sys.stderr)
        return 1

    # Preserve first-seen phase order (or sort by phase_order if provided).
    phase_order: dict[str, tuple[int, str]] = {}
    for r in rows:
        ph = str(r["phase"])
        if ph not in phase_order:
            phase_order[ph] = (int(r.get("phase_order", len(phase_order))), ph)
    ordered_phases = [ph for _, ph in sorted(phase_order.values())]

    by_phase_unsolved: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_phase_solved: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_phase_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exact_errors: list[dict[str, Any]] = []

    for r in rows:
        ph = str(r["phase"])
        by_phase_all[ph].append(r)
        if r.get("engine_exact"):
            by_phase_solved[ph].append(r)
            if r.get("exact_ref") and float(r["loss"]) > 1e-6:
                exact_errors.append(r)
        else:
            by_phase_unsolved[ph].append(r)

    if json_out:
        out = {
            "file": str(path),
            "n_total": len(rows),
            "n_engine_exact": sum(len(v) for v in by_phase_solved.values()),
            "n_unsolved": sum(len(v) for v in by_phase_unsolved.values()),
            "exact_errors": len(exact_errors),
            "all_by_phase": {ph: summarize(by_phase_all[ph]) for ph in ordered_phases},
            "unsolved_by_phase": {
                ph: summarize(by_phase_unsolved[ph])
                for ph in ordered_phases
                if by_phase_unsolved[ph]
            },
            "solved_by_phase": {
                ph: summarize(by_phase_solved[ph])
                for ph in ordered_phases
                if by_phase_solved[ph]
            },
        }
        print(json.dumps(out))
        if exact_errors:
            return 2
    else:
        print(f"\nReport for {path} (total={len(rows)})")
        print_table("All positions", [(ph, by_phase_all[ph]) for ph in ordered_phases])
        unsolved_groups = [
            (ph, by_phase_unsolved[ph])
            for ph in ordered_phases
            if by_phase_unsolved[ph]
        ]
        if unsolved_groups:
            print_table("Unsolved by engine (engine_exact=false)", unsolved_groups)
        solved_groups = [
            (ph, by_phase_solved[ph]) for ph in ordered_phases if by_phase_solved[ph]
        ]
        if solved_groups:
            print_table(
                "Already solved exactly by engine (engine_exact=true)", solved_groups
            )
        if exact_errors:
            print(
                f"\nERROR: {len(exact_errors)} positions had engine_exact=true with loss > 0 "
                f"(first id={exact_errors[0].get('id')}, loss={exact_errors[0].get('loss')})!",
                file=sys.stderr,
            )
            return 2
        elif solved_groups:
            n_ex_ref = sum(
                1 for r in rows if r.get("engine_exact") and r.get("exact_ref")
            )
            print(
                f"\nCorrectness check PASSED: {n_ex_ref} exact-ref positions with engine_exact=true all had 0.000 loss."
            )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Game-agnostic move-loss skill reporter")
    ap.add_argument("files", nargs="+", type=Path, help="Evaluation JSONL file(s)")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args()
    rc = 0
    for f in args.files:
        rc = max(rc, report_file(f, args.json))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

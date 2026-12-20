#!/usr/bin/env python3
"""Regenerate the charts and the data tables of NNUE_HISTORY.md.

Inputs:

- docs/nnue/results.jsonl: timed matches against the MCTS bots, written by
  tools/nnue_matrix.sh;
- docs/nnue/runs/<run>/log.jsonl: self-play training runs, copied from the
  training machine (``--pull``);
- docs/nnue/experiments.jsonl: timed matches of one change against the engine
  or the network before it (the tests for v4);
- docs/nnue/extra.json: numbers measured by hand (browser games,
  micro-benchmarks, evaluation error and cost, positions with exact results);
- docs/nnue/skill.json: the quality of play tests (matches with more time or
  a larger table, tests at 2 000 ms, discs lost against exact values);
- rust/nnue/src/pattern.rs: the pattern squares of the v3 network.

Outputs: the SVG files in docs/nnue/charts/ and the blocks between
``<!-- auto:NAME -->`` and ``<!-- /auto:NAME -->`` in NNUE_HISTORY.md.

    python3 tools/nnue_history.py                 # charts and tables
    python3 tools/nnue_history.py --pull <host>   # copy the run logs first

The charts follow the reader's colour scheme (light or dark) and draw their
own background, so they stay legible on any page.
"""

import argparse
import html
import itertools
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "NNUE_HISTORY.md"
RESULTS = ROOT / "docs/nnue/results.jsonl"
EXPERIMENTS = ROOT / "docs/nnue/experiments.jsonl"
EXTRA = ROOT / "docs/nnue/extra.json"
SKILL = ROOT / "docs/nnue/skill.json"
RUNS = ROOT / "docs/nnue/runs"
CHARTS = ROOT / "docs/nnue/charts"
PATTERN_RS = ROOT / "rust/nnue/src/pattern.rs"

W = 880

# (light, dark). The series colours are the validated default palette of the
# dataviz skill: c1..c3 pass the colour-blind checks as a set, and so do
# nue + alt. `nue` (NueRev) never shares a chart with c1.
COLOURS = {
    "bg": ("#ffffff", "#191919"),
    "ink": ("#191919", "#efefef"),
    "mut": ("#666666", "#9c9c9c"),
    "grid": ("#ebebeb", "#2b2b2b"),
    "axis": ("#b0b0b0", "#5c5c5c"),
    "neutral": ("#a3a3a3", "#6e6e6e"),
    "c1": ("#257de0", "#338ced"),
    "c2": ("#f47230", "#e76624"),
    "c3": ("#00b894", "#00a888"),
    "nue": ("#6a4ce2", "#9887ef"),
    "alt": ("#f2a600", "#d28e05"),
}

OPPONENTS = [
    ("mcts:champion", "ZeroRev 4×32", "c1"),
    ("mcts:zerorev6x48", "ZeroRev 6×48", "c2"),
    ("mcts:nuerev", "NueRev with MCTS", "c3"),
]
PLAYER_NAMES = {
    "ab": "NueRev v0 network, alpha-beta",
    "mcts:champion": "ZeroRev 4×32, MCTS",
    "mcts:zerorev6x48": "ZeroRev 6×48, MCTS",
    "mcts:nuerev": "NueRev v0 network, MCTS",
}
VERSION_NOTES = {
    "v0": "first engine",
    "v1": "fast evaluation",
    "v2": "Multi-ProbCut",
    "v3": "pattern network",
    "v3.1": "second network",
    "v4": "PNN2 network",
}
# (group in experiments.jsonl, name in the table, heading in the chart, note)
TEST_GROUPS = [
    ("engine", "Engine", "Faster engine", "against the v3.1 engine, same network"),
    ("search", "Search", "Search changes", "against the v4 engine, same network"),
    (
        "pnn1",
        "PNN1 network",
        "Networks with the v3 inputs (PNN1)",
        "against the v3.1 network, same search",
    ),
    (
        "pnn2",
        "PNN2 network",
        "Networks with new inputs (PNN2)",
        "against the v3.1 network, same search",
    ),
    ("total", "Engine and network", "", ""),
    ("pair", "Network pair", "", ""),
    ("laptop", "Laptop", "", ""),
]
# The conditions of the candidate chart: (ms, threads).
CONDITIONS = [(100, 1), (500, 1), (1000, 1), (100, 8), (500, 8), (1000, 8)]
CANDIDATE = "pnn2-pw-w48-b8"
RUN_META = {
    "nnue-distill": ("nue", "Start: NueRev weights"),
    "nnue-scratch": ("alt", "Start: random weights"),
}
PATTERN_NAMES = [
    "edge + 2 X",
    "corner 3×3",
    "corner 2×4",
    "row 2",
    "row 3",
    "row 4",
    "diagonal 8",
    "diagonal 7",
    "diagonal 6",
    "diagonal 5",
    "diagonal 4",
]

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


# --- SVG helpers ---------------------------------------------------------------


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def signed(v: float) -> str:
    return f"+{v:.0f}" if round(v) > 0 else f"−{abs(v):.0f}" if round(v) < 0 else "0"


class Svg:
    def __init__(self, height: int, title: str, subtitle: str = "") -> None:
        self.h = height
        self.body: list[str] = []
        self.text(24, 32, title, "t")
        if subtitle:
            self.text(24, 51, subtitle, "m")

    def add(self, s: str) -> None:
        self.body.append("  " + s)

    def text(self, x, y, s, cls="", anchor="start") -> None:
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        c = f' class="{cls}"' if cls else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}"{c}{a}>{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, cls="s-grid", width=1.0, extra="") -> None:
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'class="{cls}" stroke-width="{width}"{extra}/>'
        )

    def rect(self, x, y, w, h, cls, rx=0.0, extra="") -> None:
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" '
            f'rx="{rx}" class="{cls}"{extra}/>'
        )

    def hbar(self, x, y, w, h, cls, r=4.0) -> None:
        """A bar from the baseline `x` to the right, rounded at its data end."""
        w = max(w, 1.0)
        r = min(r, w, h / 2)
        self.add(
            f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" class="{cls}"/>'
        )

    def dot(self, x, y, r, cls) -> None:
        # The ring in the surface colour separates marks that touch.
        self.add(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls} s-bg" stroke-width="2"/>'
        )

    def path(self, points, cls, width=2.0, extra="") -> None:
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}"
            for i, (x, y) in enumerate(points)
        )
        self.add(
            f'<path d="{d}" fill="none" class="{cls}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{extra}/>'
        )

    def render(self) -> str:
        light = ";".join(f"--{k}:{v[0]}" for k, v in COLOURS.items())
        dark = ";".join(f"--{k}:{v[1]}" for k, v in COLOURS.items())
        classes = "".join(
            f".f-{k}{{fill:var(--{k})}}.s-{k}{{stroke:var(--{k})}}" for k in COLOURS
        )
        return "\n".join(
            [
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.h}" width="{W}" height="{self.h}" role="img">',
                "  <style>",
                f"    svg{{{light}}}",
                f"    @media (prefers-color-scheme: dark){{svg{{{dark}}}}}",
                f"    text{{font-family:{FONT};font-size:12px;fill:var(--ink);font-variant-numeric:tabular-nums}}",
                "    .t{font-size:15px;font-weight:600}.m{fill:var(--mut)}.b{font-weight:600}.sm{font-size:11px}",
                f"    {classes}",
                "  </style>",
                f'  <rect x="0.5" y="0.5" width="{W - 1}" height="{self.h - 1}" rx="10" class="f-bg s-grid"/>',
                *self.body,
                "</svg>",
                "",
            ]
        )

    def save(self, name: str) -> None:
        CHARTS.mkdir(parents=True, exist_ok=True)
        (CHARTS / name).write_text(self.render())


def spread(ys: list[float], gap: float) -> list[float]:
    """Move label positions apart until they are at least `gap` apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for _ in range(50):
        moved = False
        for a, b in itertools.pairwise(order):
            if out[b] - out[a] < gap:
                mid = (out[a] + out[b]) / 2
                out[a], out[b] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    return out


def nice_step(span: float, target: int = 6) -> float:
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


# --- data ----------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def player_name(player: str) -> str:
    if player in PLAYER_NAMES:
        return PLAYER_NAMES[player]
    for key, label in (
        ("pnnue-v2-w48", "Pattern w48 v2"),
        ("pnnue-v2-w32", "Pattern w32 v2"),
        ("pnnue-w48", "Pattern w48"),
        ("pnnue-w64", "Pattern w64"),
        ("pnn2-pw-w48-b8", "PNN2 pairwise w48"),
        ("weights/nnue/", "Pattern champion"),
    ):
        if key in player:
            return f"{label}, alpha-beta"
    return player


def version_of(label: str) -> str:
    return label.split()[0]


def version_rows(rows: list[dict]) -> tuple[list[str], dict[str, dict[str, dict]]]:
    """Alpha-beta matches at 100 ms on one thread: versions in order, and
    `data[opponent][version]`."""
    versions: list[str] = []
    data: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r["ms"] != 100 or r["threads"] != 1 or not r["a"].startswith("ab"):
            continue
        v = version_of(r["label"])
        if v not in versions:
            versions.append(v)
        data[r["b"]][v] = r
    return versions, data


def to_score(elo: float) -> float:
    return 1 / (1 + 10 ** (-elo / 400))


def to_elo(score: float) -> float:
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / score - 1)


def pooled(rows: list[dict]) -> list[dict]:
    """One record for each test. A match that was extended has more than one
    record in the file: the games are added, and the interval comes from the
    sum of the variances of the parts."""
    tests: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        tests[(r["group"], r["id"], r["opponent"], r["ms"], r["threads"])].append(r)
    out = []
    for parts in tests.values():
        if len(parts) == 1:
            out.append(parts[0])
            continue
        n = sum(p["games"] for p in parts)

        def mean(key, parts=parts, n=n):
            return sum(p["games"] * p[key] for p in parts) / n

        score = mean("score")
        se = (
            math.sqrt(
                sum(
                    (
                        p["games"]
                        * (to_score(p["elo_hi"]) - to_score(p["elo_lo"]))
                        / 3.92
                    )
                    ** 2
                    for p in parts
                )
            )
            / n
        )
        out.append(
            parts[0]
            | {
                "games": n,
                "score": score,
                "elo": to_elo(score),
                "elo_lo": to_elo(score - 1.96 * se),
                "elo_hi": to_elo(score + 1.96 * se),
                "a_depth": mean("a_depth"),
                "b_depth": mean("b_depth"),
            }
        )
    return out


def main_tests(tests: list[dict], group: str) -> list[dict]:
    """The tests of a group at 100 ms on one thread, the strongest first."""
    rows = [
        t for t in tests if t["group"] == group and t["ms"] == 100 and t["threads"] == 1
    ]
    return sorted(rows, key=lambda t: -t["elo"])


def run_points(rows: list[dict]) -> list[dict]:
    """One entry per generation: its training facts, its match against the
    reference network and the training time up to it (self-play + training;
    the matches are not timed)."""
    by_gen: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_gen[r["gen"]][r["kind"]] = r
    out = []
    seconds = 0.0
    for g in sorted(by_gen):
        if g == 0:
            continue
        selfplay = by_gen.get(g - 1, {}).get("selfplay")
        train = by_gen[g].get("train")
        if not selfplay or not train:
            continue
        seconds += selfplay["seconds"] + train["after"]["seconds"]
        out.append(
            {
                "gen": g,
                "minutes": seconds / 60,
                "positions": selfplay["positions"],
                "positions_per_s": selfplay["positions_per_s"],
                "value_mse": train["after"]["value_mse"],
                "top1": train["after"]["top1"],
                "match": by_gen[g].get("match"),
                "reference": by_gen[g].get("reference"),
            }
        )
    return out


def load_runs() -> list[tuple[str, list[dict]]]:
    if not RUNS.exists():
        return []
    runs = []
    for path in sorted(RUNS.iterdir()):
        points = run_points(load_jsonl(path / "log.jsonl"))
        if points:
            runs.append((path.name, points))
    return runs


def load_patterns() -> list[tuple[list[tuple[int, int]], str]]:
    """`(base squares, symmetry)` per pattern group, from the Rust source."""
    text = PATTERN_RS.read_text()
    start = text.find("const SPECS_V1")
    if start >= 0:
        text = text[start : text.index("];", start)]
    specs = re.findall(r"base: &\[([^\]]*)\],\s*sym: Sym::(\w+)", text)
    out = []
    for squares, sym in specs:
        coords = [(int(r), int(c)) for r, c in re.findall(r"\((\d+), (\d+)\)", squares)]
        out.append((coords, sym))
    return out


def pattern_instances(
    base: list[tuple[int, int]], sym: str
) -> list[set[tuple[int, int]]]:
    def rot(coords, k):
        for _ in range(k):
            coords = [(c, 7 - r) for r, c in coords]
        return coords

    turns = {"Rot4": 4, "Rot2": 2, "D4": 4}[sym]
    sets = [frozenset(rot(base, k)) for k in range(turns)]
    if sym == "D4":
        mirrored = [(c, r) for r, c in base]
        sets += [frozenset(rot(mirrored, k)) for k in range(4)]
    return [set(s) for s in sets]


# --- charts --------------------------------------------------------------------


def chart_strength(versions, data) -> None:
    svg = Svg(
        400,
        "Elo of NueRev against each MCTS bot",
        "100 ms for each move, 1 thread, 200 games for each point. Whiskers: 95 % interval.",
    )
    x0, x1, y0, y1 = 64, 650, 84, 330
    lo = min(r["elo_lo"] for d in data.values() for r in d.values())
    hi = max(r["elo_hi"] for d in data.values() for r in d.values())
    y_min = min(-100, math.floor(lo / 100) * 100)
    y_max = max(100, math.ceil(hi / 100) * 100)

    def y(v):
        return y0 + (y1 - y0) * (y_max - v) / (y_max - y_min)

    def x(i):
        pad = 60
        return x0 + pad + (x1 - x0 - 2 * pad) * i / max(1, len(versions) - 1)

    for tick in range(y_min, y_max + 1, 100):
        cls, width = ("s-axis", 1.5) if tick == 0 else ("s-grid", 1.0)
        svg.line(x0, y(tick), x1, y(tick), cls, width)
        svg.text(x0 - 8, y(tick) + 4, signed(tick), "m", "end")
    svg.text(x0 + 6, y(0) + 15, "0 = equal strength", "m sm")
    for i, v in enumerate(versions):
        svg.text(x(i), y1 + 20, v, "b", "middle")
        svg.text(x(i), y1 + 36, VERSION_NOTES.get(v, ""), "m sm", "middle")

    present = [(key, label, colour) for key, label, colour in OPPONENTS if key in data]
    offsets = [(j - (len(present) - 1) / 2) * 7 for j in range(len(present))]
    ends, starts = [], []
    for (key, label, colour), dx in zip(present, offsets):
        pts = [(i, data[key][v]) for i, v in enumerate(versions) if v in data[key]]
        for i, r in pts:
            cx = x(i) + dx
            extra = ' opacity="0.55"'
            svg.line(cx, y(r["elo_hi"]), cx, y(r["elo_lo"]), f"s-{colour}", 1.5, extra)
            for end in (r["elo_hi"], r["elo_lo"]):
                svg.line(cx - 3, y(end), cx + 3, y(end), f"s-{colour}", 1.5, extra)
        svg.path([(x(i) + dx, y(r["elo"])) for i, r in pts], f"s-{colour}")
        for i, r in pts:
            svg.dot(x(i) + dx, y(r["elo"]), 4.5, f"f-{colour}")
        starts.append((x(pts[0][0]) + dx, y(pts[0][1]["elo"]), pts[0][1]))
        ends.append(
            (x(pts[-1][0]) + dx, y(pts[-1][1]["elo"]), pts[-1][1], label, colour)
        )

    # Only the first and the last point of a line carry their value.
    for (cx, _, r), ly in zip(starts, spread([s[1] for s in starts], 15)):
        svg.text(cx - 12, ly + 4, signed(r["elo"]), "m", "end")
    for (cx, cy, r, label, colour), ly in zip(ends, spread([e[1] for e in ends], 34)):
        svg.line(cx + 8, cy, x1 + 14, ly, f"s-{colour}", 1.0, ' opacity="0.6"')
        svg.rect(x1 + 18, ly - 5, 10, 10, f"f-{colour}", 2)
        svg.text(x1 + 34, ly - 2, label, "b")
        svg.text(
            x1 + 34,
            ly + 13,
            f"{signed(r['elo'])} Elo, {100 * r['score']:.0f} % of points",
            "m sm",
        )
    svg.save("strength.svg")


def chart_scoreboard(versions, data) -> None:
    present = [(key, label, colour) for key, label, colour in OPPONENTS if key in data]
    row_h = 26
    svg = Svg(
        96 + row_h * len(versions) + 28,
        "Share of points against each MCTS bot",
        "The same games. A win is 1 point, a draw is ½ point. More than 50 %: NueRev is stronger.",
    )
    gap = 28
    pw = (W - 48 - gap * (len(present) - 1)) / len(present)
    top = 96
    for p, (key, label, colour) in enumerate(present):
        px = 24 + p * (pw + gap)
        svg.rect(px, top - 26, 10, 10, f"f-{colour}", 2)
        svg.text(px + 16, top - 17, label, "b")
        bx, bw = px + 30, pw - 30 - 44
        for i, v in enumerate(versions):
            by = top + i * row_h
            svg.text(px, by + 13, v, "m")
            svg.rect(bx, by, bw, 18, "f-grid", 4)
            if v in data[key]:
                score = data[key][v]["score"]
                svg.hbar(bx, by, bw * score, 18, f"f-{colour}")
                svg.text(px + pw, by + 13, f"{100 * score:.0f} %", "b", "end")
        mid = bx + bw / 2
        bottom = top + row_h * len(versions) - 6
        svg.line(
            mid,
            top - 4,
            mid,
            bottom,
            "s-ink",
            1.0,
            ' stroke-dasharray="2,3" opacity="0.7"',
        )
        svg.text(mid, bottom + 14, "50 %", "m sm", "middle")
    svg.save("scoreboard.svg")


def chart_browser(games: list[dict]) -> None:
    row_h = 30
    groups: list[tuple[tuple[str, str], list[dict]]] = []
    for g in games:
        key = (g["version"], g["opponent"])
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(g)
    height = 112 + row_h * len(games) + 14 * (len(groups) - 1) + 16
    svg = Svg(
        height,
        "Games in the browser: discs at the end",
        "1 s for each move, 8 threads, standard start. Each bar is one game of 64 discs.",
    )
    bx, bw = 330, 380
    top = 112
    svg.rect(bx, top - 32, 10, 10, "f-nue", 2)
    svg.text(bx + 16, top - 23, "NueRev", "b")
    svg.rect(bx + bw - 10, top - 32, 10, 10, "f-neutral", 2)
    svg.text(bx + bw - 16, top - 23, "opponent", "b", "end")
    y = top
    for (version, opponent), rows in groups:
        svg.text(24, y + 15, version, "b")
        svg.text(56, y + 15, f"against {opponent}")
        for g in rows:
            total = g["own"] + g["opp"]
            own_w = bw * g["own"] / total
            # NueRev's colour in this game, as a disc.
            fill = "f-ink" if g["colour"] == "black" else "f-bg"
            svg.add(
                f'<circle cx="262" cy="{y + 10:.1f}" r="6" class="{fill} s-ink" stroke-width="1.2"/>'
            )
            svg.text(bx - 10, y + 14, g["own"], "b", "end")
            svg.hbar(bx, y, own_w - 1, 20, "f-nue", 0)
            svg.add(
                f'<path d="M{bx + own_w + 1:.1f},{y:.1f} H{bx + bw - 4:.1f} Q{bx + bw:.1f},{y:.1f} {bx + bw:.1f},{y + 4:.1f} '
                f'V{y + 16:.1f} Q{bx + bw:.1f},{y + 20:.1f} {bx + bw - 4:.1f},{y + 20:.1f} H{bx + own_w + 1:.1f} Z" class="f-neutral"/>'
            )
            svg.text(bx + bw + 10, y + 14, g["opp"], "m")
            result = (
                "win"
                if g["own"] > g["opp"]
                else "loss"
                if g["own"] < g["opp"]
                else "draw"
            )
            mark = {"win": "▲", "loss": "▼", "draw": "="}[result]
            svg.text(
                bx + bw + 52,
                y + 14,
                f"{mark} {result}",
                "b" if result == "win" else "m",
            )
            y += row_h
        y += 14
    bottom = y - 14 - (row_h - 20)
    mid = bx + bw / 2
    svg.line(
        mid,
        top - 6,
        mid,
        bottom + 4,
        "s-ink",
        1.0,
        ' stroke-dasharray="2,3" opacity="0.7"',
    )
    svg.text(mid, bottom + 18, "32 discs", "m sm", "middle")
    svg.text(262, top - 23, "colour", "m sm", "middle")
    svg.save("browser.svg")


def chart_search(versions, data, bench: list[dict]) -> None:
    depth, speed = {}, {}
    for v in versions:
        rows = [d[v] for d in data.values() if v in d]
        depth[v] = sum(r["a_depth"] for r in rows) / len(rows)
        speed[v] = sum(r["a_nps"] for r in rows) / len(rows) / 1e6
    panels = [
        ("Search depth, plies", depth, lambda v: f"{v:.1f}"),
        ("Speed, million positions/s", speed, lambda v: f"{v:.2f}"),
    ]
    for b in bench:
        times = {v: b[v] for v in versions if v in b}
        base = times[versions[0]]
        panels.append(
            (
                f"{b['short']}, speed-up",
                {v: base / t for v, t in times.items()},
                lambda v: f"×{v:.3g}",
            )
        )
    row_h = 26
    svg = Svg(
        100 + row_h * len(versions) + 14,
        "Search: deeper and faster",
        "Depth and speed: 100 ms for each move, 1 thread. Speed-up: fixed positions, v0 = ×1.",
    )
    gap = 24
    pw = (W - 48 - gap * (len(panels) - 1)) / len(panels)
    top = 100
    for p, (title, values, fmt) in enumerate(panels):
        px = 24 + p * (pw + gap)
        svg.text(px, top - 14, title, "b sm")
        bx, bw = px + 24, pw - 24 - 46
        peak = max(values.values())
        svg.line(bx, top - 4, bx, top + row_h * len(versions) - 4, "s-axis")
        for i, v in enumerate(versions):
            by = top + i * row_h
            svg.text(px, by + 13, v, "m")
            if v in values:
                svg.hbar(bx, by, bw * values[v] / peak, 18, "f-nue")
                svg.text(bx + bw * values[v] / peak + 6, by + 13, fmt(values[v]), "b")
            else:
                svg.text(bx + 6, by + 13, "not measured", "m sm")
    svg.save("search.svg")


def chart_patterns(patterns) -> None:
    cell, board_gap = 8, 12
    board = cell * 8
    svg = Svg(
        262,
        "v3 network: the 11 pattern groups",
        "Dark: one instance. Light: its rotations and mirrors. Each square has one of 3 states: own, opponent, empty.",
    )
    total = sum(len(pattern_instances(b, s)) for b, s in patterns)
    top = 76
    x_start = (W - (len(patterns) * board + (len(patterns) - 1) * board_gap)) / 2
    for i, (base, sym) in enumerate(patterns):
        bx = x_start + i * (board + board_gap)
        instances = pattern_instances(base, sym)
        union = set().union(*instances)
        base_set = set(base)
        for r in range(8):
            for c in range(8):
                x, y = bx + c * cell, top + r * cell
                if (r, c) in base_set:
                    cls, extra = "f-nue", ""
                elif (r, c) in union:
                    cls, extra = "f-nue", ' opacity="0.3"'
                else:
                    cls, extra = "f-grid", ""
                svg.rect(x + 0.5, y + 0.5, cell - 1, cell - 1, cls, 1.5, extra)
        name = PATTERN_NAMES[i] if i < len(PATTERN_NAMES) else f"group {i}"
        svg.text(bx + board / 2, top + board + 16, name, "sm b", "middle")
        svg.text(
            bx + board / 2,
            top + board + 30,
            f"{len(base)} sq. × {len(instances)}",
            "sm m",
            "middle",
        )

    # The output heads by game phase: bucket = (discs - 4) / 8, as in pattern.rs.
    sy = top + board + 58
    sx, sw = x_start, W - 2 * x_start
    svg.text(
        sx,
        sy - 8,
        f"{total} instances feed 8 output heads. The number of discs on the board selects the head:",
        "sm m",
    )
    seg = sw / 8
    for b in range(8):
        low, high = 4 + 8 * b, min(64, 11 + 8 * b)
        opacity = 0.25 + 0.75 * b / 7
        svg.rect(
            sx + b * seg + 1, sy, seg - 2, 18, "f-nue", 3, f' opacity="{opacity:.2f}"'
        )
        svg.text(sx + (b + 0.5) * seg, sy + 34, f"{low}–{high}", "sm m", "middle")
    svg.save("patterns.svg")


def chart_eval(evals: list[dict]) -> None:
    svg = Svg(
        372,
        "Networks: evaluation error and cost",
        "Value error (MSE) on the same held-out positions. Time for one evaluation on a CPU, logarithmic scale.",
    )
    x0, x1, y0, y1 = 70, 846, 84, 312
    lx0, lx1 = 1.0, 6.0  # log10 of nanoseconds
    # A free band of 0.02 below the best network, for the note in the corner.
    y_lo = math.floor(min(e["mse"] for e in evals) * 50) / 50 - 0.02
    y_hi = math.ceil(max(e["mse"] for e in evals) * 50) / 50

    def x(ns):
        return x0 + (x1 - x0) * (math.log10(ns) - lx0) / (lx1 - lx0)

    def y(v):
        return y0 + (y1 - y0) * (y_hi - v) / (y_hi - y_lo)

    steps = round((y_hi - y_lo) / 0.02)
    for k in range(steps + 1):
        v = y_lo + 0.02 * k
        svg.line(x0, y(v), x1, y(v))
        svg.text(x0 - 8, y(v) + 4, f"{v:.2f}", "m", "end")
    for exp, label in (
        (1, "10 ns"),
        (2, "100 ns"),
        (3, "1 µs"),
        (4, "10 µs"),
        (5, "100 µs"),
        (6, "1 ms"),
    ):
        svg.line(x(10**exp), y0, x(10**exp), y1)
        svg.text(x(10**exp), y1 + 18, label, "m", "middle")
    svg.text(x0 + 10, y1 - 10, "↙ better: faster and more accurate", "m sm")
    svg.text((x0 + x1) / 2, y1 + 40, "time for one evaluation", "m sm", "middle")

    style = {"nnue": "f-nue", "teacher": "f-c2", "resnet": "f-neutral"}
    # A label goes to the right of its point, to the left, above or below:
    # the first place that is inside the plot and free of points and labels.
    marks = [(x(e["ns"]), y(e["mse"])) for e in evals]
    taken = [(cx - 8, cy - 8, cx + 8, cy + 8) for cx, cy in marks]
    for e, (cx, cy) in zip(evals, marks):
        svg.dot(cx, cy, 6, style.get(e["family"], "f-neutral"))
        time = e["ns"] / 1000
        cost = (
            f"{'≈ ' if e.get('approx') else ''}{time:.0f} µs"
            if time >= 10
            else f"{e['ns']:.0f} ns"
        )
        label = f"{e['name']}: {e['mse']:.4f}, {cost}"
        width = 5.9 * len(label)
        places = [
            (cx + 11, cy + 4, "start"),
            (cx - 11, cy + 4, "end"),
            (cx + 11, cy - 9, "start"),
            (cx - 11, cy - 9, "end"),
            (cx + 11, cy + 17, "start"),
            (cx - 11, cy + 17, "end"),
        ]
        for tx, ty, anchor in places:
            left = tx if anchor == "start" else tx - width
            box = (left, ty - 10, left + width, ty + 3)
            inside = box[0] >= x0 and box[2] <= x1
            free = all(
                box[2] < t[0] or box[0] > t[2] or box[3] < t[1] or box[1] > t[3]
                for t in taken
                if t != (cx - 8, cy - 8, cx + 8, cy + 8)
            )
            if inside and free:
                break
        taken.append(box)
        svg.text(tx, ty, label, "sm", anchor)
    lx = W - 24
    for cls, label in (
        ("f-neutral", "other ResNet"),
        ("f-c2", "teacher"),
        ("f-nue", "NNUE"),
    ):
        lx -= 6.5 * len(label)
        svg.text(lx, 32, label, "sm")
        svg.add(f'<circle cx="{lx - 10:.1f}" cy="28" r="5" class="{cls}"/>')
        lx -= 34
    svg.save("eval.svg")


def chart_selfplay(runs) -> None:
    svg = Svg(
        400,
        "Self-play: strength against training time",
        "Elo against the NueRev v0 network, 50 ms for each move, 200 games for each point. Band: 95 % interval.",
    )
    x0, x1, y0, y1 = 64, 664, 84, 322
    points = [(run, p) for run, pts in runs for p in pts if p["reference"]]
    t_max = max(p["minutes"] for _, p in points)
    t_step = nice_step(t_max, 8)
    t_max = math.ceil(t_max / t_step) * t_step
    lo = min(p["reference"]["elo"] for _, p in points)
    hi = max(p["reference"]["elo_hi"] for _, p in points)
    y_min = math.floor(lo / 100) * 100
    y_max = math.ceil(hi / 100) * 100

    def x(t):
        return x0 + (x1 - x0) * t / t_max

    def y(v):
        return y0 + (y1 - y0) * (y_max - max(v, y_min)) / (y_max - y_min)

    for tick in range(y_min, y_max + 1, 100):
        cls, width = ("s-axis", 1.5) if tick == 0 else ("s-grid", 1.0)
        svg.line(x0, y(tick), x1, y(tick), cls, width)
        svg.text(x0 - 8, y(tick) + 4, signed(tick), "m", "end")
    t = 0.0
    while t <= t_max + 1e-9:
        svg.text(x(t), y1 + 20, f"{t:g}", "m", "middle")
        t += t_step
    svg.text(
        (x0 + x1) / 2, y1 + 40, "minutes of self-play and training", "m sm", "middle"
    )

    ends = []
    for run, pts in runs:
        colour, label = RUN_META.get(run, ("neutral", run))
        pts = [p for p in pts if p["reference"]]
        upper = [(x(p["minutes"]), y(p["reference"]["elo_hi"])) for p in pts]
        lower = [(x(p["minutes"]), y(p["reference"]["elo_lo"])) for p in reversed(pts)]
        poly = " ".join(f"{px:.1f},{py:.1f}" for px, py in upper + lower)
        svg.add(f'<polygon points="{poly}" class="f-{colour}" opacity="0.16"/>')
        svg.path(
            [(x(p["minutes"]), y(p["reference"]["elo"])) for p in pts], f"s-{colour}"
        )
        for p in pts:
            svg.dot(x(p["minutes"]), y(p["reference"]["elo"]), 3.5, f"f-{colour}")
        ends.append((pts[-1], pts[0], label, colour))
        first = pts[0]
        if first["reference"]["elo"] < -100:
            svg.text(
                x(first["minutes"]) + 10,
                y(first["reference"]["elo"]) + 4,
                f"generation 1: {signed(first['reference']['elo'])}",
                "m sm",
            )
    for (last, _, label, colour), ly in zip(
        ends, spread([y(e[0]["reference"]["elo"]) for e in ends], 50)
    ):
        cx, cy = x(last["minutes"]), y(last["reference"]["elo"])
        svg.line(cx + 7, cy, x1 + 14, ly, f"s-{colour}", 1.0, ' opacity="0.6"')
        svg.rect(x1 + 18, ly - 5, 10, 10, f"f-{colour}", 2)
        svg.text(x1 + 34, ly - 2, label, "b")
        svg.text(x1 + 34, ly + 13, f"{signed(last['reference']['elo'])} Elo", "m sm")
        svg.text(
            x1 + 34,
            ly + 27,
            f"generation {last['gen']}, {last['minutes']:.0f} min",
            "m sm",
        )
    svg.save("selfplay.svg")


def chart_selfplay_detail(runs) -> None:
    svg = Svg(
        270,
        "Self-play: each generation",
        "One generation is 10 000 games, then 6 000 training steps.",
    )
    panels = [
        ("Best move found, % of positions", lambda p: 100 * p["top1"], "{:.0f}"),
        ("Self-play speed, positions/s", lambda p: p["positions_per_s"], "{:.0f}"),
    ]
    gap = 56
    pw = (W - 48 - 40 - gap) / 2
    y0, y1 = 104, 218
    g_max = max(p["gen"] for _, pts in runs for p in pts)
    lx = W - 24
    for run, _ in reversed(runs):
        colour, label = RUN_META.get(run, ("neutral", run))
        lx -= 7 * len(label)
        svg.text(lx, 32, label, "sm")
        svg.rect(lx - 16, 23, 10, 10, f"f-{colour}", 2)
        lx -= 36
    for p_index, (title, value, fmt) in enumerate(panels):
        px = 64 + p_index * (pw + gap)
        svg.text(px, y0 - 16, title, "b sm")
        values = [value(p) for _, pts in runs for p in pts]
        step = nice_step(max(values), 4)
        v_max = math.ceil(max(values) / step) * step

        def x(g, px=px):
            return px + pw * (g - 1) / max(1, g_max - 1)

        def y(v, v_max=v_max):
            return y0 + (y1 - y0) * (v_max - v) / v_max

        k = 0
        while k * step <= v_max + 1e-9:
            svg.line(
                px, y(k * step), px + pw, y(k * step), "s-axis" if k == 0 else "s-grid"
            )
            svg.text(px - 8, y(k * step) + 4, fmt.format(k * step), "m", "end")
            k += 1
        for g in range(1, g_max + 1):
            if g == 1 or g % 5 == 0:
                svg.text(x(g), y1 + 18, g, "m", "middle")
        svg.text(px + pw / 2, y1 + 36, "generation", "m sm", "middle")
        for run, pts in runs:
            colour, _ = RUN_META.get(run, ("neutral", run))
            svg.path([(x(p["gen"]), y(value(p))) for p in pts], f"s-{colour}")
            last = pts[-1]
            svg.dot(x(last["gen"]), y(value(last)), 3.5, f"f-{colour}")
    svg.save("selfplay_detail.svg")


def chart_tests(name: str, title: str, tests: list[dict], groups: list[str]) -> None:
    """Each test as its Elo interval against the version before it."""
    sections = [
        (heading, note, main_tests(tests, key))
        for key, _, heading, note in TEST_GROUPS
        if key in groups
    ]
    forest(
        name,
        title,
        "100 ms for each move, 1 thread. Point: Elo difference. Line: 95 % interval.",
        sections,
    )


def chart_candidate(tests: list[dict]) -> None:
    """The candidate for the browser at each time and number of threads."""

    def rows(group: str, test_id: str) -> list[dict]:
        found = {
            (t["ms"], t["threads"]): t
            for t in tests
            if t["group"] == group and t["id"] == test_id
        }
        return [
            found[c] | {"name": f"{c[0]} ms, {c[1]} thread{'s' if c[1] > 1 else ''}"}
            for c in CONDITIONS
            if c in found
        ]

    forest(
        "candidate.svg",
        "Candidate for the browser",
        "Pairwise network, width 48. Point: Elo difference. Line: 95 % interval.",
        [
            (
                "Engine and network",
                "against the v3.1 engine with the v3.1 network",
                rows("total", "v4+" + CANDIDATE),
            ),
            (
                "Network only",
                "against the v3.1 network, same v4 search",
                rows("pnn2", CANDIDATE),
            ),
        ],
    )


def forest(name: str, title: str, subtitle: str, sections: list[tuple]) -> None:
    """Rows of Elo intervals in sections of (heading, note, tests)."""
    sections = [s for s in sections if s[2]]
    rows = [t for _, _, ts in sections for t in ts]
    if not rows:
        return
    row_h, head_h, top = 22, 40, 78
    height = top + len(rows) * row_h + len(sections) * head_h + 44
    svg = Svg(height, title, subtitle)
    x0, x1 = 400, 670
    lo, hi = min(t["elo_lo"] for t in rows), max(t["elo_hi"] for t in rows)
    step = 20 if max(hi, 20) - min(lo, -20) <= 160 else 40
    # Limits on multiples of the step, so that 0 is always a grid line.
    v_min = min(-step, math.floor(lo / step) * step)
    v_max = max(step, math.ceil(hi / step) * step)

    def x(v):
        return x0 + (x1 - x0) * (v - v_min) / (v_max - v_min)

    bottom = height - 44
    for tick in range(v_min, v_max + 1, step):
        svg.text(x(tick), bottom + 17, signed(tick), "m", "middle")
    svg.text(x0, bottom + 33, "0 = equal strength", "m sm")

    lx = W - 24
    for sure, label in (
        (False, "interval contains 0"),
        (True, "interval does not contain 0"),
    ):
        lx -= 6.2 * len(label)
        svg.text(lx, 32, label, "sm")
        lx -= 12
        if sure:
            svg.dot(lx, 28, 4.5, "f-nue")
        else:
            svg.add(
                f'<circle cx="{lx:.1f}" cy="28" r="3.5" class="f-bg s-neutral" stroke-width="2"/>'
            )
        lx -= 18

    y = top
    for heading, note, ts in sections:
        svg.text(24, y + 22, heading, "b")
        svg.text(24 + 7.2 * len(heading) + 10, y + 22, note, "m sm")
        y += head_h
        # The grid covers the rows only, so the headings stay clear of it.
        for tick in range(v_min, v_max + 1, step):
            cls, width = ("s-axis", 1.5) if tick == 0 else ("s-grid", 1.0)
            svg.line(x(tick), y - 8, x(tick), y + len(ts) * row_h - 4, cls, width)
        for t in ts:
            cy = y + row_h / 2 - 4
            # A limit that rounds to 0 does not count as clear of 0.
            sure = round(t["elo_lo"]) > 0 or round(t["elo_hi"]) < 0
            colour = "nue" if sure else "neutral"
            svg.text(24, cy + 4, t["name"])
            svg.line(x(t["elo_lo"]), cy, x(t["elo_hi"]), cy, f"s-{colour}", 2.0)
            if sure:
                svg.dot(x(t["elo"]), cy, 4.5, "f-nue")
            else:
                svg.add(
                    f'<circle cx="{x(t["elo"]):.1f}" cy="{cy:.1f}" r="3.5" class="f-bg s-neutral" stroke-width="2"/>'
                )
            svg.text(x1 + 14, cy + 4, signed(t["elo"]), "b" if sure else "")
            svg.text(
                x1 + 48,
                cy + 4,
                f"[{signed(t['elo_lo'])}, {signed(t['elo_hi'])}]",
                "m sm",
            )
            svg.text(W - 24, cy + 4, f"{t['games']:g} games", "m sm", "end")
            y += row_h
    svg.save(name)


def chart_exact(tests: list[dict], exact: list[dict]) -> None:
    """The result on positions with a known winner against the Elo gain."""
    elo = {t["name"]: t for g in ("pnn1", "pnn2") for t in main_tests(tests, g)}
    pts = [(e, elo[e["name"]]) for e in exact if e["name"] in elo]
    base = next((e for e in exact if e["family"] == "v3.1"), None)
    if not pts or not base:
        return
    svg = Svg(
        400,
        "Correct winner on exact positions, and Elo against the v3.1 network",
        "60 000 positions with a known result. Matches: 100 ms for each move, 1 thread. Whiskers: 95 % interval.",
    )
    x0, x1, y0, y1 = 64, 820, 84, 330
    xs = [e["wld"] for e, _ in pts] + [base["wld"]]
    x_min, x_max = math.floor(min(xs) * 5) / 5, math.ceil(max(xs) * 5) / 5
    y_min = min(-20, math.floor(min(t["elo_lo"] for _, t in pts) / 20) * 20)
    y_max = max(20, math.ceil(max(t["elo_hi"] for _, t in pts) / 20) * 20)

    def x(v):
        return x0 + (x1 - x0) * (v - x_min) / (x_max - x_min)

    def y(v):
        return y0 + (y1 - y0) * (y_max - v) / (y_max - y_min)

    for tick in range(y_min, y_max + 1, 20):
        cls, width = ("s-axis", 1.5) if tick == 0 else ("s-grid", 1.0)
        svg.line(x0, y(tick), x1, y(tick), cls, width)
        svg.text(x0 - 8, y(tick) + 4, signed(tick), "m", "end")
    tick = math.ceil(x_min * 5) / 5
    while tick <= x_max + 1e-9:
        svg.text(x(tick), y1 + 18, f"{tick:.1f} %", "m", "middle")
        tick += 0.2
    svg.text(x1, y1 + 36, "positions with the correct winner", "m sm", "end")
    svg.text(x0 + 6, y0 + 4, "Elo", "m sm")

    lx = W - 24
    for colour, label in (("nue", "new inputs (PNN2)"), ("alt", "v3 inputs (PNN1)")):
        lx -= 6.2 * len(label)
        svg.text(lx, 32, label, "sm")
        lx -= 16
        svg.rect(lx, 23, 10, 10, f"f-{colour}", 2)
        lx -= 18

    for e, t in pts:
        colour = "nue" if e["family"] == "PNN2" else "alt"
        svg.line(
            x(e["wld"]),
            y(t["elo_hi"]),
            x(e["wld"]),
            y(t["elo_lo"]),
            f"s-{colour}",
            1.5,
            ' opacity="0.45"',
        )
    for e, t in pts:
        colour = "nue" if e["family"] == "PNN2" else "alt"
        svg.dot(x(e["wld"]), y(t["elo"]), 4.5, f"f-{colour}")
    svg.dot(x(base["wld"]), y(0), 4.5, "f-neutral")
    svg.text(x(base["wld"]), y(0) + 18, "v3.1 network", "sm", "middle")
    svg.save("exact.svg")


# --- tables --------------------------------------------------------------------


def chart_skill_time(skill: dict) -> None:
    """The candidate with more or less time, and the tests at 2 000 ms."""
    forest(
        "skill_time.svg",
        "More time, and the tests at 2 000 ms",
        "100 games each on 1 thread, one table test on 8 threads. Point: Elo difference. Line: 95 % interval.",
        [
            (
                "Time for each move",
                "the candidate against itself at 2 000 ms, table of 16 MB",
                skill["ladder"],
            ),
            (
                "Time, larger table",
                "the same test with a table of 64 MB",
                skill["ladder64"],
            ),
            (
                "Table size",
                "the candidate against itself",
                skill["tables"],
            ),
            ("Changes at 2 000 ms", "against the candidate", skill["tests"]),
        ],
    )


def chart_move_loss(skill: dict) -> None:
    """Discs that a move loses, on positions that the solver solved."""
    rows = skill["exact_loss"]
    groups = sorted({r["empties"] for r in rows}, reverse=True)
    row_h, head_h, top = 22, 40, 96
    height = top + len(rows) * row_h + len(groups) * head_h + 20
    svg = Svg(
        height,
        "Discs lost for each move near the end of the game",
        "100 positions for each number of empty squares. The solver gave the exact value of each move.",
    )
    x0, x1 = 150, 430
    v_max = 0.8
    cols = (x1 + 150, x1 + 280, W - 24)

    def x(v):
        return x0 + (x1 - x0) * min(v, v_max) / v_max

    svg.text(x0, top - 10, "mean loss, discs", "m sm")
    svg.text(cols[0], top - 10, "best move", "m sm", "end")
    svg.text(cols[1], top - 10, "exact search in time", "m sm", "end")
    svg.text(cols[2], top - 10, "result changed", "m sm", "end")
    y = top
    for empties in groups:
        part = sorted(
            (r for r in rows if r["empties"] == empties), key=lambda r: r["ms"]
        )
        svg.text(24, y + 22, f"{empties} empty squares", "b")
        y += head_h
        svg.line(x0, y - 8, x0, y + len(part) * row_h - 4, "s-axis", 1.5)
        for r in part:
            cy = y + row_h / 2 - 4
            svg.text(24, cy + 4, f"{r['ms']:,} ms".replace(",", " "))
            if r["loss"] > 0:
                svg.hbar(x0, cy - 6, x(r["loss"]) - x0, 12, "f-nue")
            svg.text(
                x(r["loss"]) + 8, cy + 4, f"{r['loss']:.2f}", "b" if r["loss"] else "m"
            )
            n = r["positions"]
            svg.text(cols[0], cy + 4, f"{100 * r['best'] / n:.0f} %", "", "end")
            svg.text(cols[1], cy + 4, f"{100 * r['solved'] / n:.0f} %", "m", "end")
            svg.text(
                cols[2], cy + 4, f"{100 * r['result_changed'] / n:.0f} %", "m", "end"
            )
            y += row_h
    svg.save("move_loss.svg")


def interval(r: dict | None) -> str:
    # A match of a few games with one result has no interval.
    if not r or r["elo_lo"] == r["elo_hi"]:
        return ""
    return f"{signed(r['elo'])} [{signed(r['elo_lo'])}, {signed(r['elo_hi'])}]"


def table_matches(rows: list[dict]) -> str:
    out = [
        "| Version | Player | ms | Opponent | Games | Points | Elo [95 %] | Depth | Speed |",
        "|---|---|---:|---|---:|---:|---|---:|---:|",
    ]
    for r in rows:
        ab = r["a"].startswith("ab")
        depth = f"{r['a_depth']:.1f}" if ab else ""
        speed = (
            f"{r['a_nps'] / 1000:.0f} k positions/s"
            if ab
            else f"{r['a_nodes']:.0f} simulations/move"
        )
        out.append(
            f"| {r['label']} | {player_name(r['a'])} | {r['ms']:g} | {player_name(r['b'])} "
            f"| {r['games']:g} | {100 * r['score']:.1f} % | {interval(r)} | {depth} | {speed} |"
        )
    return "\n".join(out)


def table_runs(runs) -> str:
    out = [
        "| Run | Generation | Minutes | Positions | Value MSE | Best move | Against the last generation | Against the v0 network |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for run, pts in runs:
        for p in pts:
            out.append(
                f"| {run} | {p['gen']} | {p['minutes']:.0f} | {p['positions']} | {p['value_mse']:.4f} "
                f"| {100 * p['top1']:.1f} % | {interval(p['match'])} | {interval(p['reference'])} |"
            )
    return "\n".join(out)


def table_browser(games: list[dict]) -> str:
    out = [
        "| Version | Opponent | NueRev colour | NueRev discs | Opponent discs |",
        "|---|---|---|---:|---:|",
    ]
    for g in games:
        out.append(
            f"| {g['version']} | {g['opponent']} | {g['colour']} | {g['own']} | {g['opp']} |"
        )
    return "\n".join(out)


def table_bench(bench: list[dict], versions: list[str]) -> str:
    cols = [v for v in versions if any(v in b for b in bench)]
    out = ["| Benchmark | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for b in bench:
        out.append(
            f"| {b['name']} | "
            + " | ".join(f"{b[v]:g} {b['unit']}" for v in cols)
            + " |"
        )
    return "\n".join(out)


def table_evals(evals: list[dict]) -> str:
    out = ["| Network | Value MSE | Time for one evaluation |", "|---|---:|---:|"]
    for e in sorted(evals, key=lambda e: e["mse"]):
        cost = f"≈ {e['ns'] / 1000:.0f} µs" if e.get("approx") else f"{e['ns']} ns"
        out.append(f"| {e['name']} | {e['mse']:.4f} | {cost} |")
    return "\n".join(out)


def table_tests(tests: list[dict]) -> str:
    out = [
        "| Test | Change | Opponent | ms | Threads | Games | Points | Elo [95 %] | Depth | Opponent depth |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for key, label, _, _ in TEST_GROUPS:
        rows = [t for t in tests if t["group"] == key]
        for t in sorted(rows, key=lambda t: (t["ms"], t["threads"], -t["elo"])):
            b_depth = f"{t['b_depth']:.1f}" if t["b_depth"] else ""
            out.append(
                f"| {label} | {t['name']} | {t['opponent']} | {t['ms']:g} | {t['threads']} "
                f"| {t['games']:g} | {100 * t['score']:.1f} % | {interval(t)} "
                f"| {t['a_depth']:.1f} | {b_depth} |"
            )
    return "\n".join(out)


def table_exact(exact: list[dict]) -> str:
    out = [
        "| Network | Inputs | Correct winner | Time for one evaluation |",
        "|---|---|---:|---:|",
    ]
    for e in sorted(exact, key=lambda e: -e["wld"]):
        out.append(f"| {e['name']} | {e['family']} | {e['wld']:.2f} % | {e['ns']} ns |")
    return "\n".join(out)


def table_skill(skill: dict) -> str:
    out = [
        "| Test | Opponent | ms | Games | Points | Elo [95 %] | Depth | Opponent depth |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for key, table in (("ladder", "16 MB"), ("ladder64", "64 MB")):
        for r in skill[key]:
            out.append(
                f"| Candidate at {r['name']}, table of {table} | Candidate at 2 000 ms | {r['ms']:g} "
                f"| {r['games']:g} | {100 * r['score']:.1f} % | {interval(r)} "
                f"| {r['depth']:.1f} | {r['ref_depth']:.1f} |"
            )
    for r in skill["tables"] + skill["tests"] + skill["mpc"]:
        out.append(
            f"| {r['name']} | {r['opponent']} | {r['ms']:g} | {r['games']:g} "
            f"| {100 * r['score']:.1f} % | {interval(r)} | {r['depth']:.1f} | {r['ref_depth']:.1f} |"
        )
    out += [
        "",
        "| Empty squares | ms | Positions | Exact search in time | Mean loss, discs | Best move | Result changed |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(skill["exact_loss"], key=lambda r: (-r["empties"], r["ms"])):
        n = r["positions"]
        out.append(
            f"| {r['empties']} | {r['ms']:g} | {n} | {100 * r['solved'] / n:.0f} % "
            f"| {r['loss']:.2f} ± {r['loss_se']:.2f} | {100 * r['best'] / n:.0f} % "
            f"| {100 * r['result_changed'] / n:.0f} % |"
        )
    return "\n".join(out)


def table_patterns(patterns) -> str:
    out = ["| Group | Squares | Instances |", "|---|---:|---:|"]
    for i, (base, sym) in enumerate(patterns):
        out.append(
            f"| {PATTERN_NAMES[i]} | {len(base)} | {len(pattern_instances(base, sym))} |"
        )
    return "\n".join(out)


# --- entry point ---------------------------------------------------------------


def pull(host: str, remote_dir: str) -> None:
    """Copy the run logs from the training machine, without its paths."""
    listing = subprocess.run(
        ["ssh", host, f"ls {remote_dir}/weights/*/log.jsonl"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    for remote in listing:
        run = Path(remote).parent.name
        text = subprocess.run(
            ["ssh", host, f"cat {remote}"], capture_output=True, text=True, check=True
        ).stdout
        lines = []
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for side in ("a", "b"):
                if side in row:
                    kind, _, path = row[side].partition(":")
                    row[side] = (
                        f"{kind}:{'/'.join(Path(path).parts[-2:])}" if path else kind
                    )
            lines.append(json.dumps(row))
        target = RUNS / run / "log.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n")
        print(f"{run}: {len(lines)} lines")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--pull", metavar="HOST", help="copy the run logs from this ssh host first"
    )
    parser.add_argument(
        "--remote-dir", default="reversi", help="the checkout on that host"
    )
    args = parser.parse_args()
    if args.pull:
        pull(args.pull, args.remote_dir)

    rows = load_jsonl(RESULTS)
    extra = json.loads(EXTRA.read_text())
    versions, data = version_rows(rows)
    runs = load_runs()
    patterns = load_patterns()
    tests = pooled(load_jsonl(EXPERIMENTS))
    exact = extra.get("exact", [])
    skill = json.loads(SKILL.read_text())

    chart_strength(versions, data)
    chart_scoreboard(versions, data)
    chart_browser(extra["browser_games"])
    chart_search(versions, data, extra["bench"])
    chart_patterns(patterns)
    chart_eval(extra["evals"])
    if runs:
        chart_selfplay(runs)
        chart_selfplay_detail(runs)
    chart_tests(
        "search_tests.svg", "Search changes for v4", tests, ["engine", "search"]
    )
    chart_tests("network_tests.svg", "Networks for v4", tests, ["pnn1", "pnn2"])
    chart_exact(tests, exact)
    chart_candidate(tests)
    chart_skill_time(skill)
    chart_move_loss(skill)

    blocks = {
        "matches": table_matches(rows),
        "browser": table_browser(extra["browser_games"]),
        "bench": table_bench(extra["bench"], versions),
        "evals": table_evals(extra["evals"]),
        "patterns": table_patterns(patterns),
        "runs": table_runs(runs),
        "tests": table_tests(tests),
        "exact": table_exact(exact),
        "skill": table_skill(skill),
    }
    text = DOC.read_text()
    for key, body in blocks.items():
        text, count = re.subn(
            rf"(<!-- auto:{key} -->\n).*?(<!-- /auto:{key} -->)",
            lambda m, body=body: m.group(1) + body + "\n" + m.group(2),
            text,
            flags=re.DOTALL,
        )
        if not count:
            print(f"NNUE_HISTORY.md has no block auto:{key}")
    DOC.write_text(text)


if __name__ == "__main__":
    main()

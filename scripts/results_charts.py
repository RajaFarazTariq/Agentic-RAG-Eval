"""Draw the README's two results charts as SVG files, from every graded run.

Run from the repo root, after grading each run with scripts/grade_run.py:
    python -m scripts.results_charts                          # results/test -> assets/
    python -m scripts.results_charts results/dev --out tmp    # another folder of runs

Writes two charts, one colour per model:
- results_accuracy_time.svg: each system's accuracy with its 95% interval, next to its time
  per answer, so the cost of every added step is visible beside what it gains.
- results_by_type.svg: the share of each question type answered correctly, system by system.

The SVG is written directly, with no plotting library. It follows the reader's light or dark
mode, and its description lists every plotted value for screen readers; the README tables
hold the same numbers. Charts are only drawn when every run is fully graded.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from scripts.common import use_utf8_output
from scripts.results_table import (LABELS, TYPE_LABELS, TYPES, correct_count, load_reports, names,
                                   problems, wilson_interval)
from src.config import PROJECT_ROOT

WIDTH = 960
LEFT = 24  # left edge of the titles and row labels
# Light and dark colour of each model, in order (checked for colour-blind readers in both modes).
SERIES = (("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70"))
# Surface, ink, secondary ink, muted ink and gridlines, light then dark.
CHROME = {"surface": ("#fcfcfb", "#1a1a19"), "ink": ("#0b0b0b", "#f0efec"),
          "ink-2": ("#52514e", "#c3c2b7"), "muted": ("#898781", "#898781"), "grid": ("#e1e0d9", "#2c2c2a")}


def style() -> str:
    """Colours as CSS variables, swapped in dark mode; text and marks refer to them by role."""
    def variables(mode: int) -> str:
        return " ".join([f"--{name}: {pair[mode]};" for name, pair in CHROME.items()]
                        + [f"--s{i}: {pair[mode]};" for i, pair in enumerate(SERIES)])
    series = "\n".join(f"  .s{i} {{ fill: var(--s{i}); }} .l{i} {{ stroke: var(--s{i}); }}"
                       for i in range(len(SERIES)))
    return f"""<style>
  svg {{ {variables(0)} }}
  @media (prefers-color-scheme: dark) {{ svg {{ {variables(1)} }} }}
  text {{ font-family: system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; font-size: 12px; fill: var(--ink-2); }}
  .title {{ font-size: 16px; font-weight: 600; fill: var(--ink); }}
  .panel {{ font-size: 13px; font-weight: 600; fill: var(--ink); }}
  .tick {{ fill: var(--muted); font-variant-numeric: tabular-nums; }}
  .bg {{ fill: var(--surface); }}
  .grid {{ stroke: var(--grid); stroke-width: 1; }}
  .dot {{ stroke: var(--surface); stroke-width: 2; }}
  .line {{ fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }}
  .interval {{ stroke-opacity: 0.55; }}
{series}
</style>"""


def text(x: float, y: float, content: str, cls: str = "", anchor: str = "start") -> str:
    """An SVG text element, its content escaped."""
    attributes = (f' class="{cls}"' if cls else "") + (f' text-anchor="{anchor}"' if anchor != "start" else "")
    return f'<text x="{x:.1f}" y="{y:.1f}"{attributes}>{escape(content)}</text>'


def line(x1: float, y1: float, x2: float, y2: float, cls: str) -> str:
    """An SVG line element."""
    return f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'


def dot(x: float, y: float, series: int, radius: float) -> str:
    """An SVG circle for one result, coloured by its series (the model)."""
    return f'<circle class="dot s{series}" cx="{x:.1f}" cy="{y:.1f}" r="{radius:g}"/>'


def svg(height: float, title: str, description: str, body: list[str]) -> str:
    """A whole chart: its size, a title and description for screen readers, styles and body."""
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" width="{WIDTH}" '
        f'height="{height:.0f}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(description)}</desc>',
        style(),
        f'<rect class="bg" width="{WIDTH}" height="{height:.0f}" rx="8"/>',
        *body, "</svg>", ""])


def model_names(reports: list[dict[str, Any]]) -> list[str]:
    """The models in table order (smallest first); each gets the next colour."""
    models = list(dict.fromkeys(names(report)[1] for report in reports))
    if len(models) > len(SERIES):
        raise ValueError(f"the charts show at most {len(SERIES)} models, not {len(models)}")
    return models


def system_names(reports: list[dict[str, Any]]) -> list[str]:
    """The systems of the reports, in table order, each once."""
    return list(dict.fromkeys(report["run"]["system"] for report in reports))  # already in order


def by_run(reports: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """The reports by (system, model name)."""
    return {(report["run"]["system"], names(report)[1]): report for report in reports}


def header(title: str, subtitle: str, models: list[str]) -> list[str]:
    """Title, subtitle and the legend: a dot in each model's colour, then its name."""
    body = [text(LEFT, 32, title, "title"), text(LEFT, 52, subtitle)]
    x = LEFT
    for i, model in enumerate(models):
        body += [dot(x + 6, 70, i, 5), text(x + 16, 74, model)]
        x += 16 + 7.5 * len(model) + 24
    return body


def seconds_step(longest: float) -> float:
    """A round tick step that gives at most 5 steps up to the longest time."""
    for step in (1, 2, 4, 5, 10, 20, 30, 60, 120):
        if longest / step <= 5:
            return step
    return math.ceil(longest / 5)


def accuracy_time_chart(reports: list[dict[str, Any]]) -> str:
    """One row per system: accuracy dots with 95% intervals, and time per answer beside them."""
    models, systems, runs = model_names(reports), system_names(reports), by_run(reports)
    acc_left, acc_right, time_left, time_right = 260, 660, 744, WIDTH - LEFT
    top, row_height = 124, 40
    bottom = top + row_height * len(systems)
    longest = max(report["summary"]["mean_seconds"] or 0 for report in reports)
    step = seconds_step(longest)
    time_max = max(step, math.ceil(longest / step) * step)

    def acc_x(share: float) -> float:
        return acc_left + share * (acc_right - acc_left)

    def time_x(seconds: float) -> float:
        return time_left + seconds / time_max * (time_right - time_left)

    questions = len(reports[0]["rows"])
    body = header("Accuracy and time per answer, by system",
                  f"{questions} questions per run. Lines: the 95% interval of each accuracy (Wilson score). "
                  "Time: mean seconds per answer.", models)
    body += [text(acc_left, 108, "Accuracy", "panel"), text(time_left, 108, "Seconds per answer", "panel")]
    for share in (0, 0.2, 0.4, 0.6, 0.8, 1):
        body += [line(acc_x(share), top - 6, acc_x(share), bottom + 4, "grid"),
                 text(acc_x(share), bottom + 22, f"{share:.0%}", "tick", "middle")]
    for k in range(int(round(time_max / step)) + 1):
        seconds = k * step
        body += [line(time_x(seconds), top - 6, time_x(seconds), bottom + 4, "grid"),
                 text(time_x(seconds), bottom + 22, f"{seconds:g} s", "tick", "middle")]

    description = []
    for row, system in enumerate(systems):
        middle = top + row * row_height + row_height / 2
        body.append(text(LEFT, middle + 4, LABELS.get(system, system)))
        for i, model in enumerate(models):
            report = runs.get((system, model))
            if report is None or not report["rows"]:
                continue
            y = middle + (i - (len(models) - 1) / 2) * 10
            correct, total = correct_count(report), len(report["rows"])
            low, high = wilson_interval(correct, total)
            body += [line(acc_x(low), y, acc_x(high), y, f"line interval l{i}"),
                     dot(acc_x(correct / total), y, i, 5)]
            seconds = report["summary"]["mean_seconds"]
            if seconds is not None:
                body.append(dot(time_x(seconds), y, i, 5))
            description.append(f"{LABELS.get(system, system)} with {model}: accuracy {correct / total:.0%} "
                               f"(95% interval {low:.0%} to {high:.0%})"
                               + (f", {seconds:.1f} s per answer." if seconds is not None else "."))
    return svg(bottom + 40, "Accuracy and time per answer, by system", " ".join(description), body)


def by_type_chart(reports: list[dict[str, Any]]) -> str:
    """One small panel per question type: the share answered correctly, from system 1 to the last."""
    models, systems, runs = model_names(reports), system_names(reports), by_run(reports)
    found = {kind for report in reports for kind in report["summary"]["by_type"]}
    kinds = [kind for kind in TYPES if kind in found] + sorted(found - set(TYPES))
    left, right, gap, pad = 64, WIDTH - LEFT, 20, 12
    panel_width = (right - left - gap * (len(kinds) - 1)) / len(kinds)
    top, plot_height = 124, 170
    bottom = top + plot_height

    def y_of(share: float) -> float:
        return bottom - share * plot_height

    body = header("Correct answers by question type",
                  "The share of each type's questions answered correctly, system by system.", models)
    description = []
    for p, kind in enumerate(kinds):
        x0 = left + p * (panel_width + gap)
        size = next(r["summary"]["by_type"][kind]["questions"] for r in reports if kind in r["summary"]["by_type"])
        label = TYPE_LABELS.get(kind, kind)
        body.append(text(x0, 108, f"{label} ({size})", "panel"))
        for share in (0, 0.25, 0.5, 0.75, 1):
            body.append(line(x0, y_of(share), x0 + panel_width, y_of(share), "grid"))
            if p == 0:
                body.append(text(left - 8, y_of(share) + 4, f"{share:.0%}", "tick", "end"))

        def x_of(index: int) -> float:
            if len(systems) == 1:
                return x0 + panel_width / 2
            return x0 + pad + index * (panel_width - 2 * pad) / (len(systems) - 1)

        for index in range(len(systems)):
            body.append(text(x_of(index), bottom + 20, str(index + 1), "tick", "middle"))
        for i, model in enumerate(models):
            shift = (i - (len(models) - 1) / 2) * 6  # side by side, so equal values both show
            points, counts = [], []
            for index, system in enumerate(systems):
                stats = runs.get((system, model), {}).get("summary", {}).get("by_type", {}).get(kind)
                if stats and stats["questions"]:
                    points.append((x_of(index) + shift, y_of(stats["correct"] / stats["questions"])))
                    counts.append(f"{stats['correct']} correct with system {index + 1}")
            if len(points) > 1:
                path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
                body.append(f'<polyline class="line l{i}" points="{path}"/>')
            body += [dot(x, y, i, 4) for x, y in points]
            if counts:
                description.append(f"{label} ({size}), {model}: " + ", ".join(counts) + ".")
    key = " · ".join(f"{n} {LABELS.get(system, system)}" for n, system in enumerate(systems, start=1))
    body.append(text(left, bottom + 46, f"Systems: {key}"))
    return svg(bottom + 64, "Correct answers by question type", " ".join(description), body)


CHARTS = {"results_accuracy_time.svg": accuracy_time_chart, "results_by_type.svg": by_type_chart}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the results charts from every graded run.")
    parser.add_argument("folder", type=Path, nargs="?", default=PROJECT_ROOT / "results" / "test",
                        help="folder holding <model>/<system>.graded.json (default: results/test)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "assets",
                        help="folder for the SVG files (default: assets)")
    args = parser.parse_args()

    use_utf8_output()
    reports = load_reports(args.folder)
    if not reports:
        sys.exit(f"No graded runs in {args.folder}: grade them first with scripts.grade_run")
    unfinished = [" with ".join(names(report)).replace(" *", "") for report in reports if any(problems(report))]
    if unfinished:
        sys.exit("Grading is incomplete for: " + "; ".join(unfinished)
                 + ". Finish it with scripts.grade_run --resume first.")
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, chart in CHARTS.items():
        path = args.out / filename
        path.write_text(chart(reports), encoding="utf-8", newline="\n")
        print("wrote", path)


if __name__ == "__main__":
    main()

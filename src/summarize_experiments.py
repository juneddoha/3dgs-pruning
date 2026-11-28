"""Join the recorded FPS and GPU timings with the Bonsai pruning and PSNR results."""

import argparse
import csv
import math
import os
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib.colors import HexColor

from evaluate import ROOT, model_key, plot_results
from pruning import METHODS
from run_experiments import KEEP_PERCENTS


METRICS = {
    "FPS": ("fps_mean", "fps_sd"),
    "GPU_Median_ms": ("gpu_median_mean_ms", "gpu_median_sd_ms"),
    "GPU_P95_ms": ("gpu_p95_mean_ms", "gpu_p95_sd_ms"),
}
TRIALS = {1, 2, 3}
INK = HexColor("#182637")
MUTED = HexColor("#475569")
STYLES = {
    "random": ("#006896", "FilledCircle", None),
    "opacity": ("#AE4817", "FilledSquare", [7, 3]),
    "importance": ("#6B4E99", "FilledDiamond", [2, 3]),
    "original": ("#475569", None, [5, 4]),
    "size": ("#006896", "FilledCircle", None),
}
RETENTION_TICKS = sorted(KEEP_PERCENTS)
CSV_NAME = "final_results.csv"
GRAPH_NAMES = ("mean_psnr_by_retention.pdf", "gpu_time_by_retention.pdf",
               "ply_size_by_retention.pdf", "psnr_gpu_tradeoff.pdf")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def summarize(input_dir):
    rows = read_csv(input_dir / "view01_view02_psnr.csv")
    expected = {("original", 100)} | {(method, keep) for method in METHODS for keep in KEEP_PERCENTS}
    if len(rows) != len(expected) or {model_key(row) for row in rows} != expected:
        raise ValueError("Expected one PSNR row per pruning model and one original")

    measurements = {"Original": {}}
    measurements.update({f"{method.title()} {keep}": {} for method, keep in expected if method != "original"})
    for row in read_csv(input_dir / "fps_results.csv"):
        name, trial = row["Model"], int(row["Trial"])
        if name not in measurements or trial not in TRIALS or trial in measurements[name]:
            raise ValueError(f"Unexpected or duplicate benchmark sample: {name}, trial {trial}")
        values = {metric: float(row[metric]) for metric in METRICS}
        if any(not math.isfinite(value) or value <= 0 for value in values.values()):
            raise ValueError(f"Benchmark values must be finite and positive: {name}, trial {trial}")
        if values["GPU_P95_ms"] < values["GPU_Median_ms"]:
            raise ValueError(f"GPU P95 is lower than GPU median: {name}, trial {trial}")
        measurements[name][trial] = values

    statistics = {}
    for name, samples in measurements.items():
        if samples.keys() != TRIALS:
            raise ValueError(f"Expected trials 1 to 3 for {name}")
        summary = {}
        for metric, (average_field, sd_field) in METRICS.items():
            values = [sample[metric] for sample in samples.values()]
            summary[average_field], summary[sd_field] = mean(values), stdev(values)
        statistics[name] = summary

    baseline = statistics["Original"]
    for row in rows:
        method, keep = model_key(row)
        name = "Original" if method == "original" else f"{method.title()} {keep}"
        row.update(speed_view="view01", speed_viewport_width_px=1278,
                   speed_viewport_height_px=1171, speed_sample_count=len(TRIALS))
        row.update(statistics[name])
        for metric in ("gpu_median", "gpu_p95"):
            original_ms = baseline[f"{metric}_mean_ms"]
            model_ms = row[f"{metric}_mean_ms"]
            row[f"{metric}_reduction_percent"] = 100 * (original_ms - model_ms) / original_ms
            row[f"{metric}_speedup_x"] = original_ms / model_ms
    return rows


def label(figure, x, y, content, size=10, *, color=INK, bold=False, anchor="start"):
    figure.add(String(x, y, content, fontName="Helvetica-Bold" if bold else "Helvetica",
                      fontSize=size, fillColor=color, textAnchor=anchor))


def figure_header(width, title, subtitle):
    figure = Drawing(width, 385)
    label(figure, 61, 348, title, 22, bold=True)
    label(figure, 61, 326, subtitle, 11, color=MUTED)
    return figure


def add_plot(figure, bounds, series, x_axis, y_axis, *, connect=True):
    plot = LinePlot()
    plot.x, plot.y, plot.width, plot.height = bounds
    plot.data = [points for _, points in series]
    for axis, spec in ((plot.xValueAxis, x_axis), (plot.yValueAxis, y_axis)):
        axis.valueMin, axis.valueMax, axis.valueSteps, axis.labelTextFormat = spec
        axis.strokeColor = MUTED
        axis.labels.fontName = "Helvetica"
        axis.labels.fontSize = 10
        axis.labels.fillColor = MUTED
    plot.yValueAxis.visibleGrid = True
    plot.yValueAxis.gridStrokeColor = HexColor("#dbe3ec")
    for index, (method, _) in enumerate(series):
        color, marker, dash = STYLES[method]
        line = plot.lines[index]
        line.strokeColor = HexColor(color)
        line.strokeWidth = 1.4 if method == "original" else 2
        line.strokeDashArray = dash
        line.lineStyle = "joinedLine" if connect else None
        if marker:
            line.symbol = makeMarker(marker, size=6, strokeColor=line.strokeColor)
    figure.add(plot)
    return plot


def add_legend(figure, methods, *, connect=True):
    for index, method in enumerate(methods):
        x, y = 61 + 111 * index, 302
        color, marker, dash = STYLES[method]
        color = HexColor(color)
        if connect:
            figure.add(Line(x, y, x + 23, y, strokeColor=color, strokeWidth=1.6, strokeDashArray=dash))
        if marker:
            figure.add(makeMarker(marker, x=x + 11, y=y, size=6, fillColor=color, strokeColor=color))
        label(figure, x + 30, y - 3.5, method.title())


def save_figure(figure, path):
    figure.save(formats=["pdf"], outDir=str(path.parent), fnRoot=path.stem)


def plot_gpu_times(rows, path):
    figure = figure_header(720, "GPU frame time by Gaussian retention",
                           "View01 fixed camera. Each point is the mean of three samples.")
    add_legend(figure, (*METHODS, "original"))
    original = next(row for row in rows if row["method"] == "original")
    x_axis = (20, 80, RETENTION_TICKS, "%d%%")
    y_axis = (1.55, 2.85, [1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8], "%.1f")
    for x, metric, title in ((61, "gpu_median_mean_ms", "GPU median (ms)"),
                             (405, "gpu_p95_mean_ms", "GPU P95 (ms)")):
        baseline = original[metric]
        series = [("original", [(20, baseline), (80, baseline)])]
        series += [(method, sorted((int(row["target_keep_percent"]), row[metric])
                                   for row in rows if row["method"] == method)) for method in METHODS]
        add_plot(figure, (x, 71, 264, 195), series, x_axis, y_axis)
        label(figure, x, 275, title, bold=True)
        label(figure, x + 264, 275, f"Original {baseline:.2f} ms", color=MUTED, anchor="end")
        label(figure, x + 132, 36, "Gaussian retention (%)", 11, anchor="middle")
    save_figure(figure, path)


def plot_sizes(rows, path):
    sizes = {}
    for row in rows:
        keep, size = int(row["target_keep_percent"]), int(row["file_bytes"])
        if sizes.setdefault(keep, size) != size:
            raise ValueError(f"Model sizes differ at {keep}% retention")
    points = [(keep, size / 2**20) for keep, size in sorted(sizes.items())]
    figure = figure_header(560, "PLY file size by Gaussian retention",
                           "All three pruning methods have the same file size at each retention level.")
    plot = add_plot(figure, (61, 72, 444, 215), [("size", points)],
                    (20, 105, sorted(sizes), "%d%%"), (0, 183, [0, 40, 80, 120, 160], "%d"))
    plot.lineLabelFormat = "%.2f"
    plot.lineLabels.fontName = "Helvetica"
    plot.lineLabels.fontSize = 10
    plot.lineLabels.fillColor = INK
    label(figure, 61, 300, "File size (MiB)")
    label(figure, 283, 36, "Gaussian retention (%)", 11, anchor="middle")
    save_figure(figure, path)


def plot_tradeoff(rows, path):
    figure = figure_header(560, "PSNR and GPU frame time trade-off",
                           "PSNR averaged across View01 and View02. GPU time measured in View01.")
    add_legend(figure, METHODS, connect=False)
    groups = [sorted((int(row["target_keep_percent"]), row["gpu_median_mean_ms"], float(row["mean_psnr_db"]))
                     for row in rows if row["method"] == method) for method in METHODS]
    series = [(method, [(x, y) for _, x, y in points]) for method, points in zip(METHODS, groups)]
    plot = add_plot(figure, (61, 72, 444, 206), series,
                    (1.60, 2.36, [1.6, 1.8, 2.0, 2.2], "%.1f"),
                    (15, 42, [15, 20, 25, 30, 35, 40], "%d"), connect=False)
    plot.lineLabelFormat = "values"
    plot.lineLabelArray = [[f"{keep}%" for keep, _, _ in points] for points in groups]
    plot.lineLabels.fontName = "Helvetica"
    plot.lineLabels.fontSize = 9
    plot.lineLabels.fillColor = INK
    # Random 75% and Importance 50% share 1.97 ms. Separate their labels.
    plot.lineLabels[(METHODS.index("importance"), RETENTION_TICKS.index(50))].dx = 19
    label(figure, 61, 285, "Mean PSNR (dB)")
    label(figure, 283, 36, "Mean GPU median frame time (ms)", 11, anchor="middle")
    save_figure(figure, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    figures_dir = args.output_dir / "graphs/final"
    csv_path = args.output_dir / CSV_NAME
    destinations = [figures_dir / name for name in GRAPH_NAMES] + [csv_path]
    try:
        rows = summarize(ROOT / "outputs")
        figures_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as directory:
            staging = Path(directory)
            with (staging / CSV_NAME).open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(
                    {field: f"{value:.6f}" if isinstance(value, float) else value
                     for field, value in row.items()}
                    for row in rows
                )
            psnr_rows = [dict(row, mean_psnr_db=float(row["mean_psnr_db"])) for row in rows]
            plot_results(psnr_rows, staging / GRAPH_NAMES[0], "both")
            for plot, name in zip((plot_gpu_times, plot_sizes, plot_tradeoff), GRAPH_NAMES[1:]):
                plot(rows, staging / name)

            published = []
            try:
                for path in destinations:
                    os.link(staging / path.name, path)
                    published.append(path)
            except (OSError, KeyboardInterrupt):
                for path in reversed(published):
                    path.unlink()
                raise
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote results for {len(rows)} models and {len(GRAPH_NAMES)} graphs")
    print(csv_path)
    print(figures_dir)


if __name__ == "__main__":
    main()

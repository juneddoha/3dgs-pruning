"""Evaluate the Bonsai renders. Requires NumPy, Pillow and ReportLab."""

import argparse
import csv
import math
import os
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib.colors import HexColor

from pruning import METHODS
from run_experiments import KEEP_PERCENTS


ROOT = Path(__file__).resolve().parents[1]
RENDER_ROOT = Path("outputs/renders")
VIEWS = ("view01", "view02")
SIZE = (1280, 720)
REFERENCE = "original.png"


def load_rgb(path):
    with path.open("rb") as source:
        header = source.read(25)
        source.seek(0)
        with Image.open(source) as image:
            if image.format != "PNG" or image.size != SIZE:
                raise ValueError(f"{path}: expected a 1280x720 PNG, got {image.format} {image.size}")
            # Byte 24 is the IHDR bit depth. Pillow also maps 16-bit RGB to RGB mode.
            if header[24:25] != b"\x08" or image.mode not in ("RGB", "RGBA"):
                raise ValueError(f"{path}: expected 8-bit RGB or RGBA samples")
            return np.asarray(image, dtype=np.int32)[:, :, :3]


def model_key(row):
    return row["method"], int(row["target_keep_percent"])


def evaluate(view="view01"):
    expected = {("original", 100): REFERENCE}
    expected.update({(method, keep): f"{method}_{keep}.png"
                     for method in METHODS for keep in KEEP_PERCENTS})
    render_dir = RENDER_ROOT / view
    missing = sorted(name for name in expected.values() if not (ROOT / render_dir / name).is_file())
    if missing:
        raise ValueError(f"Missing PNGs in {render_dir}: {', '.join(missing)}")

    with (ROOT / "outputs/pruning_results.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    keys = [model_key(row) for row in rows]
    if len(keys) != len(expected) or set(keys) != expected.keys():
        raise ValueError("Pruning CSV must contain the original and one row per method and keep ratio")

    reference = load_rgb(ROOT / render_dir / REFERENCE)
    for row, key in zip(rows, keys):
        name = expected[key]
        if name == REFERENCE:
            mse = 0.0
        else:
            model = PureWindowsPath(row["file"])
            if model.name != Path(name).with_suffix(".ply").name:
                raise ValueError(f"Pruning CSV model {model} does not match render {name}")
            difference = reference - load_rgb(ROOT / render_dir / name)
            mse = float(np.mean(difference**2, dtype=np.float64))
        psnr = math.inf if mse == 0 else 10 * math.log10(255**2 / mse)
        row.update(
            view=view,
            render_png=(render_dir / name).as_posix(),
            reference_png=(render_dir / REFERENCE).as_posix(),
            width_px=SIZE[0],
            height_px=SIZE[1],
            mse_rgb=mse,
            psnr_db=psnr,
        )
    return rows


def compare_views():
    rows = evaluate("view01")
    view02 = {model_key(row): row for row in evaluate("view02")}
    for row in rows:
        other = view02[model_key(row)]
        row.pop("view")
        for field in ("render_png", "reference_png", "mse_rgb", "psnr_db"):
            row[f"view01_{field}"] = row.pop(field)
            row[f"view02_{field}"] = other[field]
        row["mean_psnr_db"] = (row["view01_psnr_db"] + row["view02_psnr_db"]) / 2
    return rows


def plot_results(rows, path, view="view01"):
    combined = view == "both"
    metric = "mean_psnr_db" if combined else "psnr_db"
    view_label = "View01 and View02" if combined else view.capitalize()
    subtitle = ("Arithmetic mean of full-frame RGB PSNR across both views" if combined
                else "Full-frame RGB PSNR relative to original.png")
    axis_label = "Mean PSNR (dB)" if combined else "PSNR (dB)"
    drawing = Drawing(560, 385)
    ink = HexColor("#182637")
    muted = HexColor("#475569")
    drawing.add(String(61, 348, f"Bonsai {view_label} pruning quality",
                       fontName="Helvetica-Bold", fontSize=22, fillColor=ink))
    drawing.add(String(61, 326, subtitle,
                       fontName="Helvetica", fontSize=11, fillColor=muted))

    plot = LinePlot()
    plot.x, plot.y, plot.width, plot.height = 61, 72, 444, 206
    variants = [row for row in rows if row["method"] in METHODS]
    plot.data = [sorted((int(row["target_keep_percent"]), row[metric])
                        for row in variants if row["method"] == method and math.isfinite(row[metric]))
                 for method in METHODS]
    finite_values = [psnr for series in plot.data for _, psnr in series]
    low = 5 * math.floor(min(finite_values, default=0) / 5)
    high = 5 * math.ceil(max(finite_values, default=0) / 5)
    plot.xValueAxis.valueMin, plot.xValueAxis.valueMax = 20, 80
    plot.xValueAxis.valueSteps = sorted(KEEP_PERCENTS)
    plot.xValueAxis.labelTextFormat = "%d%%"
    plot.yValueAxis.valueMin, plot.yValueAxis.valueMax = low, high + 2
    plot.yValueAxis.valueSteps = list(range(low, high + 1, 5))
    plot.yValueAxis.visibleGrid = True
    plot.yValueAxis.gridStrokeColor = HexColor("#dbe3ec")
    for axis in (plot.xValueAxis, plot.yValueAxis):
        axis.labels.fontName = "Helvetica"
        axis.labels.fontSize = 10
        axis.labels.fillColor = muted
        axis.strokeColor = muted

    styles = [("#006896", "FilledCircle", None), ("#AE4817", "FilledSquare", [7, 3]),
              ("#6B4E99", "FilledDiamond", [2, 3])]
    for index, (color, marker, dash) in enumerate(styles):
        line = plot.lines[index]
        line.strokeColor = HexColor(color)
        line.strokeWidth = 2
        line.strokeDashArray = dash
        line.symbol = makeMarker(marker, size=5.5, strokeColor=line.strokeColor)
        x, y = 61 + 114 * index, 304
        drawing.add(Line(x, y, x + 26, y, strokeColor=line.strokeColor,
                         strokeWidth=2, strokeDashArray=dash))
        drawing.add(makeMarker(marker, x=x + 13, y=y, size=5.5,
                               fillColor=line.strokeColor, strokeColor=line.strokeColor))
        drawing.add(String(x + 34, y - 3.5, METHODS[index].title(),
                           fontName="Helvetica", fontSize=10, fillColor=ink))
    drawing.add(plot)

    drawing.add(String(61, 285, axis_label, fontName="Helvetica", fontSize=10, fillColor=ink))
    drawing.add(String(283, 36, "Gaussian retention (%)", textAnchor="middle",
                       fontName="Helvetica", fontSize=11, fillColor=ink))
    if len(finite_values) != len(variants):
        drawing.add(String(61, 13, "Pixel-identical variants (+inf dB) are listed in the CSV.",
                           fontName="Helvetica", fontSize=9, fillColor=muted))
    drawing.save(formats=["pdf"], outDir=str(path.parent), fnRoot=path.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=(*VIEWS, "both"), default="view01")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    combined = args.view == "both"
    stem = "view01_view02" if combined else args.view
    csv_path = args.output_dir / f"{stem}_psnr.csv"
    graph_suffix = "mean_psnr" if combined else "psnr"
    graph_path = args.output_dir / "graphs" / f"{stem}_{graph_suffix}.pdf"
    try:
        rows = compare_views() if combined else evaluate(args.view)
        graph_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as staging:
            staging = Path(staging)
            with (staging / csv_path.name).open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(
                    {field: f"{value:.9f}" if isinstance(value, float) else value
                     for field, value in row.items()}
                    for row in rows
                )
            plot_results(rows, staging / graph_path.name, args.view)
            os.link(staging / graph_path.name, graph_path)
            try:
                os.link(staging / csv_path.name, csv_path)
            except (OSError, KeyboardInterrupt):
                graph_path.unlink()
                raise
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    count = len(VIEWS) if combined else 1
    print(f"Verified {count * len(rows)} PNGs and evaluated {len(rows) - 1} variants "
          f"at {SIZE[0]}x{SIZE[1]} across {count} view(s)")
    print(csv_path)
    print(graph_path)


if __name__ == "__main__":
    main()

"""SEED-VIG full-recording threshold contrasts against the held-out majority."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from seedvig_exact_stats import holm, interval, tails
from seedvig_offline import qualified, score

ROOT = Path("artifacts/seedvig_full")
WEEK = Path("artifacts/seedvig_week1")
MODELS = {"LR": "LR", "balancedLR": "Weighted LR", "histC": "HistGB",
          "EEGNet": "EEGNet", "ShallowConvNet": "ShallowConvNet"}


def predictions(model, experiment, task, archive):
    name = f"loeo_{task}_{model}_20261203_{experiment}.npz"
    if model in ("EEGNet", "ShallowConvNet"):
        path = ROOT / "full_outputs" / name if task == "primary" else io.BytesIO(archive.read(name))
    else:
        path = ROOT / "cpu" / f"loeo_{task}_local_{model}_{experiment}.npz"
    with np.load(path) as data:
        meta = json.loads(str(data["metadata"]))
        assert meta["test"] == [experiment] and meta["model"] == model and meta["task"] == task
        np.testing.assert_array_equal(data["epoch"], np.arange(885))
        cuts = (.35, .70) if task == "primary" else (.15, .35)
        y = np.digitize(data["perclos"], cuts)
        np.testing.assert_array_equal(y, data["truth"])
        ref = np.full_like(y, np.bincount(y).argmax())
        return data["perclos"], qualified(y), score(y, data["source_0"].argmax(1), True), score(y, ref, True)


def paired_scores():
    names = json.loads((WEEK / "data_and_folds.json").read_text())["experiments"]
    rows = []
    with ZipFile(WEEK / "seedvig_sensitivity_results.zip") as archive:
        for model, label in MODELS.items():
            for exp in names:
                a, ok_a, fa, ra = predictions(model, exp, "primary", archive)
                b, ok_b, fb, rb = predictions(model, exp, "old", archive)
                np.testing.assert_array_equal(a, b)
                if ok_a and ok_b:
                    rows.append([label, exp, fb, rb, fb-rb, fa, ra, fa-ra, (fa-ra)-(fb-rb)])
    frame = pd.DataFrame(rows, columns=["Model", "Experiment", "Old F1", "Old ref", "Old gain",
                                        "Primary F1", "Primary ref", "Primary gain", "Difference"])
    assert frame.Experiment.nunique() == 21 and (frame.groupby("Model").size() == 21).all()
    return frame


def summarize(frame):
    rows = []
    for label, group in frame.groupby("Model", sort=False):
        d = group.Difference.to_numpy()
        hl = np.median(((d[:, None] + d) / 2)[np.triu_indices(len(d))])
        p = min(1., 2 * min(tails(d, 0.)))
        rows.append([label, len(d), group["Old gain"].median(), group["Primary gain"].median(),
                     hl, *interval(d, .025), p, int((d > 0).sum())])
    table = pd.DataFrame(rows, columns=["Model", "n", "Median old", "Median primary", "HL",
                                        "Lower 95%", "Upper 95%", "Two-sided p", "Positive n"])
    table["Holm p"] = holm(table["Two-sided p"].values)
    return table


def add_sheet(path, summary, pairs):
    wb = load_workbook(path)
    title = "SEED threshold diagnostic"
    if title in wb.sheetnames:
        del wb[title]
    ws = wb.create_sheet(title, wb.sheetnames.index("SEED sensitivity") + 1)
    ws.freeze_panes = "C6"
    ws.sheet_view.showGridLines = False
    for i, width in enumerate([22, 28, 17, 20, 17, 17, 17, 18, 17, 17], 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    for i, note in enumerate([
        "S6   |   SEED-VIG   •   Full-recording LOEO   •   K = 0   •   Common eligible experiments",
        "Old = 0.15/0.35. Primary = 0.35/0.70. Gain = macro-F1 minus the target majority score under the same cuts. Difference = primary gain minus old gain.",
        "Pointwise 95% signed-rank intervals. Exact two-sided tests against zero with Holm correction across five models. Neural seed 20261203. Spectral features are epoch-local.",
        "Fig. 6(e,f) uses the source majority. See SEED sensitivity for that separate contrast."], 1):
        ws.merge_cells(start_row=i, end_row=i, start_column=1, end_column=10)
        ws.cell(i, 1, note).font = Font(name="Calibri", size=11, bold=i == 1, color="163956")
        ws.row_dimensions[i].height = 22
    for start, table in [(5, summary), (13, pairs)]:
        for j, header in enumerate(table.columns, 1):
            c = ws.cell(start, j, header)
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="163956")
        for i, row in enumerate(table.itertuples(index=False, name=None), start + 1):
            for j, value in enumerate(row, 1):
                c = ws.cell(i, j, value)
                if isinstance(value, float):
                    c.number_format = "0.000000" if start == 5 and j in (8, 10) else "0.0000"
                if i % 2 == 0:
                    c.fill = PatternFill("solid", fgColor="EAF2F7")
    ws.auto_filter.ref = f"A13:I{ws.max_row}"
    guide = wb["Guide"]
    if title not in [c.value for c in guide["A"]]:
        guide.append([title, "S6. Diagnostic majority. Five paired threshold contrasts and 105 experiment-level records."])
        guide.cell(guide.max_row, 2).alignment = Alignment(wrap_text=True)
        guide.row_dimensions[guide.max_row].height = 45
    wb.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, help="Add S6 to an existing Tables.xlsx")
    args = parser.parse_args()
    pairs = paired_scores()
    summary = summarize(pairs)
    for name, table in [("pairs", pairs), ("summary", summary)]:
        table.to_csv(ROOT / f"threshold_diagnostic_{name}.csv", index=False)
    if args.workbook:
        add_sheet(args.workbook, summary, pairs)
    print(summary.to_string(index=False))

"""Batch runs, tables and figures for the nuclear translocation tool.

A run analyses every field, summarises the experiment (conditions per repetition,
fold changes, responders, comparisons; see ``bio.experiment``) and writes:

``results.xlsx``       Read me, Summary, Comparisons, Sensitivity, Conditions, Shape, Fields, Cells, Settings,
                       How to cite
``summary.csv``        one row per condition across repetitions
``comparisons.csv``    each comparison per repetition and across repetitions
``sensitivity.csv``    each comparison with the other measures of N/C and for cells of matched size
``shape.csv``          cell shape per repetition and condition
``per_condition.csv``  one row per repetition and condition
``per_field.csv``      one row per field (image pair)
``per_cell.csv``       one row per nucleus, measured or not
``histograms.csv``     the paper method's normalised ROI histograms
``summary.png``, ``cells.png``, ``histograms.png``, ``overlays/``
``settings.yaml``      everything needed to repeat the run; ``CITATION.txt``

``combine_results`` does the same summary for result folders analysed separately
(for example one per repetition).
"""

from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path
from typing import Callable

import numpy as np

from .. import __version__
from ..citation import citation_text
from ..core.imageio import load_image
from ..core.render import save_png, translocation_overlay
from ..core.report import (  # noqa: F401 - default_output_dir is re-exported
    default_output_dir,
    INK, INK2, SERIES, SERIES_2, SURFACE, Progress, _figure, _points_with_mean, _ref_line, _safe, _settings_rows,
    _style, write_csv, write_settings_yaml, write_xlsx,
)
from .experiment import (
    DIRECTION_MIN_PCT, SIZE_BINS, SIZE_MIN_CELLS, ExperimentDesign, ExperimentSummary, combine_result_folders,
    summarise_experiment,
)
from .translocation import (
    NEIGHBOUR_RADIUS, FieldResult, FieldSpec, TranslocationSettings, analyse_field, fallback_method,
    fallback_smoothing,
)

REPETITION_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a")  # categorical slots 1-3 (validated for scatter)
REPETITION_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")  # more repetitions than colours
NUCLEAR_COLOUR = SERIES  # categorical slot 1
CYTO_COLOUR = SERIES_2  # categorical slot 2

FIELD_FIRST = [
    "field", "condition", "repetition", "method", "nuclear_file", "target_file",
    # per-cell lab protocol
    "n_cells_analysed", "median_nc", "q1_nc", "q3_nc", "mean_nc", "sd_nc", "median_cn", "mean_cn",
    "median_nc_raw", "median_nc_rolling_ball", "median_nc_ring", "median_nc_cell", "median_nc_territory",
    "mean_nuc_corr", "mean_cyto_corr", "background_mean", "background_source", "rolling_ball_radius", "measure_on",
    "responder_fraction", "n_particles", "n_nuclei", "excluded_cells", "nucleus_diameter_px", "cytoplasm_region",
    "second_cytoplasm", "cell_outline_threshold", "median_cell_area_px", "median_nucleus_area_px", "median_neighbours",
    "neighbour_radius_px", "segmentation_method", "segmentation_fallback", "nuclear_threshold_failed",
    "segmentation_snr",
    # paper method
    "paper_ratio", "paper_ok", "paper_nuclear_mean", "paper_cytoplasm_mean", "paper_nuclear_area_px",
    "paper_cytoplasm_area_px", "nuclear_threshold", "target_threshold", "threshold_method", "nuclei_count",
    "nuclear_mask_fraction", "target_mask_fraction", "warnings",
]
CELL_FIRST = [
    "field", "condition", "repetition", "cell", "included", "exclusion_reason", "nc_ratio", "cn_ratio", "nuc_mean",
    "cyto_mean", "background_mean", "nuc_corr", "cyto_corr", "log2_nc", "nc_raw", "nc_rolling_ball", "nc_ring",
    "nc_cell", "nc_territory", "dapi_mean", "nucleus_area_px", "nucleus_area_um2", "nucleus_perimeter_px",
    "circularity", "nucleus_solidity", "nuclear_pixels", "cytoplasm_pixels", "cell_area_px", "cell_area_um2",
    "neighbours", "x", "y",
]
COND_FIRST = [
    "repetition", "condition", "n_fields", "n_cells", "field_median_nc_mean", "field_median_nc_sd",
    "field_median_nc_sem", "fold_change", "fold_reference", "responder_fraction", "responder_cutoff", "responder_rule",
    "median_nc", "q1_nc", "q3_nc", "mean_nc", "sd_nc", "median_cn", "mean_cn", "mean_nuc_corr", "mean_cyto_corr",
    "paper_ratio_mean", "paper_ratio_sd", "paper_ratio_sem", "paper_fields_used", "paper_fields_excluded",
    "nuclei_count", "criteria_notes",
]
SUMMARY_FIRST = ["condition", "n_repetitions", "n_fields", "n_cells", "mean", "sd", "sem"]
COMP_FIRST = ["repetition", "condition_a", "condition_b", "n_a", "n_b", "n_repetitions", "mean_a", "mean_b",
              "difference", "difference_pct", "ratio", "ratio_ci_low", "ratio_ci_high", "per_repetition",
              "same_direction", "welch_t", "welch_p", "paired_t", "paired_p", "paired_p_log", "fold_reference_a",
              "fold_reference_b", "fold_change_a", "fold_change_b", "fold_ratio", "fold_ratio_ci_low",
              "fold_ratio_ci_high", "fold_ratio_p", "test"]
SENS_FIRST = ["repetition", "condition_a", "condition_b", "difference_pct", "difference_pct_raw",
              "difference_pct_rolling_ball", "difference_pct_ring", "difference_pct_cell", "difference_pct_territory",
              "difference_pct_size_matched", "size_matched_share", "size_ratio", "size_measure", "measures_agree"]
SHAPE_FIRST = ["repetition", "condition", "n_cells", "median_cell_area_px", "median_nucleus_area_px",
               "median_neighbours", "median_nucleus_solidity", "median_circularity", "reference",
               "cell_area_vs_reference", "nucleus_area_vs_reference"]


# ---------------------------------------------------------------------- figures


def _values_for(field_rows: list[dict], cond: str, rep: str | None, per_cell: bool, exclude_failed: bool) -> np.ndarray:
    from .experiment import _f, _true
    from .pairing import condition_key

    k = condition_key(cond)
    out = []
    for r in field_rows:
        if condition_key(str(r.get("condition") or "(none)")) != k or (rep is not None and str(r.get("repetition")) != rep):
            continue
        if per_cell:
            out.append(_f(r.get("median_nc")))
        elif not exclude_failed or _true(r.get("paper_ok", True)):
            out.append(_f(r.get("paper_ratio")))
    return np.array(out, dtype=np.float64)


def experiment_figure(path: Path, exp: ExperimentSummary, field_rows: list[dict],
                      exclude_failed: bool = True) -> Path | None:
    """Field values per condition in each repetition (mean ± SD), then the repetitions together."""
    if not exp.conditions:
        return None
    per_cell = exp.measure.startswith("median")
    reps = exp.repetitions
    shown = reps if len(reps) <= 4 else []
    n = len(shown) + (1 if len(reps) > 1 else 0) or 1
    width = max(3.6, 0.55 * len(exp.order) + 1.6)
    fig, axes = _figure(n, width, 3.8)
    rng = np.random.default_rng(0)
    ylab = "Median N/C per field" if per_cell else "Paper N/C per field"
    panels = [(ax, rep) for ax, rep in zip(axes, shown or reps[:1])]
    for ax, rep in panels:
        _style(ax)
        vals = [_values_for(field_rows, c, rep, per_cell, exclude_failed) for c in exp.order]
        _points_with_mean(ax, exp.order, vals, rng)
        _ref_line(ax, 1.0, "N = C")
        ax.set_ylabel(ylab, color=INK, fontsize=10)
        ax.set_title(f"Repetition {rep} (fields; mean ± SD)" if len(reps) > 1 else "Fields (mean ± SD)",
                     color=INK, fontsize=10, loc="left")
    if len(reps) > 1:
        ax = axes[-1]
        _style(ax)
        by = {(r["repetition"], r["condition"]): r for r in exp.conditions}
        key = "field_median_nc_mean" if per_cell else "paper_ratio_mean"
        for j, rep in enumerate(reps):
            xs, ys = [], []
            for i, c in enumerate(exp.order):
                row = by.get((rep, c))
                if row is not None and math.isfinite(row.get(key, math.nan)):
                    xs.append(i + (j - (len(reps) - 1) / 2) * 0.08)
                    ys.append(row[key])
            colour = REPETITION_COLOURS[j] if len(reps) <= 3 else SERIES
            ax.scatter(xs, ys, s=34, color=colour, edgecolor=SURFACE, linewidth=1.2, zorder=3,
                       label=_rep_label(rep) if len(reps) <= 3 else None)
        for i, o in enumerate(exp.overall):
            if math.isfinite(o["mean"]):
                sd = o["sd"] if math.isfinite(o["sd"]) else 0.0
                ax.errorbar(exp.order.index(o["condition"]) + 0.3, o["mean"], yerr=sd, fmt="_", color=INK,
                            markersize=12, capsize=3, linewidth=1.0, zorder=4)
        ax.set_xticks(range(len(exp.order)))
        long = max((len(c) for c in exp.order), default=0) > 10
        ax.set_xticklabels(exp.order, rotation=20 if long else 0, ha="right" if long else "center", color=INK)
        ax.set_xlim(-0.6, len(exp.order) - 0.4)
        _ref_line(ax, 1.0, "N = C")
        ax.set_title("Repetitions (mean ± SD across repetitions)", color=INK, fontsize=10, loc="left")
        if len(reps) <= 3:
            ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    return path


def _rep_label(rep: str) -> str:
    """A repetition in a legend: "repetition 2" for a bare number, else its own label (e.g. "Rep 3")."""
    return f"repetition {rep}" if str(rep)[:1].isdigit() else str(rep)


def superplot(ax, field_rows: list[dict], cell_rows: list[dict], order: list[str], rng: np.random.Generator) -> None:
    """SuperPlot (Lord et al. 2020): the cells coloured by repetition, each repetition's value on top of them.

    A repetition's value is the mean of its field medians, as in the analysis; the values of one repetition are
    joined across conditions, and the black bar is their mean.
    """
    from .experiment import _f, _true
    from .pairing import condition_key
    from ..core.experiment import order_repetitions

    field_rep = {str(r.get("field")): str(r.get("repetition") or "1") for r in field_rows}
    reps = order_repetitions([str(r.get("repetition") or "1") for r in field_rows])
    # three hues tell repetitions apart in a scatter; past three, one hue and a marker shape for each repetition
    few = len(reps) <= len(REPETITION_COLOURS)
    colour = {rep: (REPETITION_COLOURS[j] if few else SERIES) for j, rep in enumerate(reps)}
    marker = {rep: ("o" if few else REPETITION_MARKERS[j % len(REPETITION_MARKERS)]) for j, rep in enumerate(reps)}
    pos = {condition_key(c): i for i, c in enumerate(order)}
    cells: dict[tuple[str, int], list[float]] = {}
    for x in cell_rows:
        i = pos.get(condition_key(str(x.get("condition") or "(none)")))
        v = _f(x.get("nc_ratio"))
        if i is None or not _true(x.get("included", True)) or not (math.isfinite(v) and v > 0):
            continue
        rep = str(x.get("repetition") or field_rep.get(str(x.get("field")), "1") or "1")
        cells.setdefault((rep, i), []).append(v)
    values: dict[tuple[str, int], list[float]] = {}
    for r in field_rows:
        i = pos.get(condition_key(str(r.get("condition") or "(none)")))
        v = _f(r.get("median_nc"))
        if i is not None and math.isfinite(v):
            values.setdefault((str(r.get("repetition") or "1"), i), []).append(v)
    every = np.concatenate([np.asarray(v) for v in cells.values()]) if cells else np.array([])
    cap = max(200, 1500 // max(1, len(reps)))
    xs_, ys_, cs_ = [], [], []
    for (rep, i), v in sorted(cells.items()):
        v = np.asarray(v)
        show = v if v.size <= cap else rng.choice(v, cap, replace=False)
        xs_.append(i + rng.uniform(-0.28, 0.28, show.size))
        ys_.append(show)
        cs_ += [colour[rep]] * show.size
    if cs_:  # in random order, so that no repetition hides the others
        k = rng.permutation(len(cs_))
        ax.scatter(np.concatenate(xs_)[k], np.concatenate(ys_)[k], s=4, c=np.array(cs_)[k], alpha=0.22, linewidth=0,
                   zorder=2)
    means: dict[int, list[float]] = {}
    for j, rep in enumerate(reps):
        xs, ys = [], []
        for i in range(len(order)):
            v = values.get((rep, i))
            if v:
                xs.append(i + (j - (len(reps) - 1) / 2) * 0.1)
                ys.append(float(np.mean(v)))
                means.setdefault(i, []).append(ys[-1])
        if not xs:
            continue
        ax.plot(xs, ys, color=colour[rep], linewidth=0.8, alpha=0.35, zorder=3)
        ax.scatter(xs, ys, s=46, color=colour[rep], marker=marker[rep], edgecolor=SURFACE, linewidth=1.3, zorder=4,
                   label=_rep_label(rep))
    for i, v in means.items():
        ax.plot([i - 0.3, i + 0.3], [np.mean(v)] * 2, color=INK, linewidth=1.8, zorder=5)
    ax.set_xticks(range(len(order)))
    long = max((len(c) for c in order), default=0) > 10
    ax.set_xticklabels(order, rotation=20 if long else 0, ha="right" if long else "center", color=INK)
    ax.set_xlim(-0.6, len(order) - 0.4)
    _ref_line(ax, 1.0, "N = C")
    ax.set_ylabel("N/C = Nuc_corr / Cyto_corr", color=INK, fontsize=10)
    ax.set_title("Cells by repetition (SuperPlot)", color=INK, fontsize=10, loc="left")
    top = float(np.percentile(every, 99.5)) if every.size else 2.0  # the top 0.5% of the cells are out of view
    room = 0.05
    if len(reps) > 1:  # the legend in one row when it fits the panel, above the cells
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        r = FigureCanvasAgg(ax.figure).get_renderer()
        kw = dict(frameon=False, fontsize=8, labelcolor=INK, loc="upper left", handletextpad=0.2, columnspacing=1.0)
        leg = ax.legend(ncol=len(reps), **kw)
        if leg.get_window_extent(r).width > ax.get_window_extent(r).width:
            leg = ax.legend(ncol=1 if few else 2, **kw)
        room = leg.get_window_extent(r).height / ax.get_window_extent(r).height + 0.06
    ax.set_ylim(0, top / max(0.4, 1.0 - room))


def cells_figure(path: Path, field_rows: list[dict], cell_rows: list[dict], order: list[str],
                 exclude_failed: bool = True) -> Path | None:
    """SuperPlot of the per-cell N/C per condition, and the paper-method ratio per field."""
    if not field_rows:
        return None
    per_cell = bool(cell_rows)
    rng = np.random.default_rng(0)
    width = max(3.6, 0.55 * len(order) + 1.6)
    fig, axes = _figure(2 if per_cell else 1, width, 3.8)
    k = 0
    if per_cell:
        ax = axes[0]
        _style(ax)
        superplot(ax, field_rows, cell_rows, order, rng)
        k = 1
    ax = axes[k]
    _style(ax)
    vals = [_values_for(field_rows, c, None, False, exclude_failed) for c in order]
    _points_with_mean(ax, order, vals, rng)
    _ref_line(ax, 1.0, "N = C")
    ax.set_ylabel("N/C ratio per field", color=INK, fontsize=10)
    ax.set_title("Per field, Noursadeghi et al. 2008 (mean ± SD)", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    return path


def translocation_figure(path: Path, results: list[FieldResult]) -> Path | None:
    """Per-cell and per-field figure of a list of field results (kept from version 0.1)."""
    rows = [dict(r.summary) for r in results]
    cells = [c for r in results for c in r.cells]
    order = list(dict.fromkeys(r.condition or "(none)" for r in results))
    return cells_figure(path, rows, cells, order)


def condition_histograms(results: list[FieldResult]) -> dict[str, dict]:
    """Mean normalised ROI histograms per condition (as Fig. 2B of the paper)."""
    out: dict[str, dict] = {}
    for r in results:
        h = getattr(r, "histograms", None)
        if not h:
            continue
        c = r.condition or "(none)"
        d = out.setdefault(c, {"intensity": h["intensity"], "nuclear_pct": [], "cytoplasm_pct": []})
        if len(d["intensity"]) != len(h["intensity"]) or not np.allclose(d["intensity"], h["intensity"]):
            continue  # different bit depths within one condition: keep the first kind
        d["nuclear_pct"].append(h["nuclear_pct"])
        d["cytoplasm_pct"].append(h["cytoplasm_pct"])
    for c, d in out.items():
        d["nuclear_pct"] = np.mean(d["nuclear_pct"], axis=0)
        d["cytoplasm_pct"] = np.mean(d["cytoplasm_pct"], axis=0)
    return out


def histogram_figure(path: Path, per_condition: dict[str, dict]) -> Path | None:
    if not per_condition:
        return None
    conds = list(per_condition)[:6]
    fig, axes = _figure(len(conds), 4.0, 3.3)
    for ax, c in zip(axes, conds):
        _style(ax)
        d = per_condition[c]
        x = np.asarray(d["intensity"])
        keep = x >= (1 if x[1] - x[0] >= 1 else x[1])  # the zero bin is not a data point
        ax.plot(x[keep], d["nuclear_pct"][keep], color=NUCLEAR_COLOUR, linewidth=1.6, label="Nuclear")
        ax.plot(x[keep], d["cytoplasm_pct"][keep], color=CYTO_COLOUR, linewidth=1.6, label="Cytoplasmic")
        ax.set_xlabel("Target intensity", color=INK, fontsize=9)
        ax.set_ylabel("Frequency (%)", color=INK, fontsize=9)
        ax.set_title(c, color=INK, fontsize=10, loc="left")
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    return path


# ---------------------------------------------------------------------- tables


REGION_NAMES = {"cell": "the whole cell", "ring": "a perinuclear ring", "territory": "the territory of the nucleus"}


def readme_text(exp: ExperimentSummary, design: ExperimentDesign, n_fields: int, n_warned: int,
                source: str = "", cytoplasm: str = "", measure_on: str = "corrected",
                others: tuple[str, ...] = ()) -> str:
    """The Read me sheet; ``others`` are the other measures of N/C the cells have (e.g. "nc_raw", "nc_ring")."""
    reps = exp.repetitions
    per_cell = exp.measure.startswith("median")
    rule = next((r.get("responder_rule") for r in exp.conditions if r.get("responder_rule")), "")
    lines = [
        f"MicrosCount {__version__} · Bio & Cells · nuclear translocation",
        f"Created {_dt.datetime.now().strftime('%d %B %Y %H:%M')}" + (f" · {source}" if source else ""),
        f"{n_fields} field(s) in {len(reps)} repetition(s) ({', '.join(reps)}); conditions: {', '.join(exp.order)}.",
        "",
        "SHEETS",
        "Summary        one row per condition: its value in each repetition, mean ± SD across repetitions, "
        "fold change and responders",
        "Comparisons    each comparison in each repetition, then across repetitions",
    ]
    if exp.sensitivity:
        lines.append("Sensitivity    each comparison with the other measures of N/C and for cells of matched size: "
                     "does the result depend on how N/C is measured?")
    lines.append("Conditions     one row per repetition and condition: field values, pooled cells, fold change, "
                 "responders, paper-method ratio")
    if exp.shape:
        lines.append("Shape          cell shape per repetition and condition (median cell and nucleus area, "
                     "neighbours), against the condition's reference")
    lines.append("Fields         one row per field (image pair), with its warnings")
    if per_cell:
        lines.append("Cells          one row per nucleus found, measured or not (with the reason)")
    lines += [
        "Settings       every setting used",
        "",
        "DEFINITIONS",
    ]
    if per_cell:
        region = {"cell": "Cyto_Mean between boundary 1 (the nucleus, from the nuclear stain) and boundary 2 (the "
                          "cell outlined on the target channel)",
                  "ring": "Cyto_Mean in a ring around the nucleus",
                  "territory": "Cyto_Mean in the cell pixels within reach of the nucleus"}.get(cytoplasm, "")
        image = ("the raw target channel (the rolling ball only finds the cells)" if measure_on == "raw" else
                 "the target channel after the rolling ball")
        lines.append("N/C per cell = Nuc_corr / Cyto_corr, Nuc_corr = Nuc_Mean − Background_Mean, Cyto_corr = "
                     f"Cyto_Mean − Background_Mean, on {image}; Background_Mean from the cell-free area.")
        if region:
            lines.append(f"Nuc_Mean inside the nucleus; {region}; both measured on the target channel only.")
        lines.append("Field value = median N/C of the cells measured in the field.")
        what = {"nc_raw": "nc_raw (on the raw target, with the background of its cell-free area)",
                "nc_rolling_ball": "nc_rolling_ball (after the rolling ball, with the background of its cell-free "
                                   "area)"}
        also = [what.get(k) or f"{k} (with {REGION_NAMES.get(k[3:], k[3:])} as the cytoplasm)" for k in others]
        if also:
            lines.append("The same cells measured in other ways (Cells sheet; their field medians in the Fields "
                         "sheet): " + "; ".join(also) + ". The main measure decides which cells count.")
        lines.append(f"Neighbours = other nuclei whose centre lies within {NEIGHBOUR_RADIUS:g} nucleus diameters.")
    else:
        lines.append("Field value = paper-method N/C (Noursadeghi et al. 2008): mean target intensity in the nuclear "
                     "mask / in the target mask minus the nuclear mask.")
    lines += [
        "Condition value = mean ± SD of its field values within a repetition (fields are technical replicates).",
        "Across repetitions = mean ± SD of the repetition values (the repetitions are the independent replicates).",
        f"Control: {design.control or '(none set)'}.",
        "Fold change = condition value / value of its reference condition in the same repetition "
        "(the control unless another reference was set).",
    ]
    if per_cell:
        lines.append(f"Responders = share of measured cells {rule or 'above the cut-off'} (per repetition).")
    lines += [
        "Comparisons within a repetition: Welch t-test on the field values. Exploratory: fields of one dish are not "
        "independent experiments.",
        "Comparisons across repetitions: difference in each repetition, whether its direction agrees, and a paired "
        "t-test on the repetition values when there are at least 3 repetitions. Ratio = geometric mean of B/A over "
        "the repetitions, with its 95% confidence interval and a paired t-test on the logarithms (paired_p_log).",
        "Fold ratio: when A and B each have their own reference (e.g. drug + stimulus against drug, vehicle + "
        "stimulus against vehicle), fold change of B / fold change of A; 1 = the same response. Across repetitions: "
        "geometric mean, 95% confidence interval and paired t-test on the log fold changes (fold_ratio_p).",
    ]
    if exp.sensitivity:
        lines.append(f"Sensitivity: the difference B vs A with every measure of N/C the run holds; cells of matched "
                     f"size = the median N/C of B against A within {SIZE_BINS} classes of cell area (nucleus area "
                     f"without cell outlines), averaged over the classes with at least {SIZE_MIN_CELLS} cells of "
                     f"each; size_matched_share = the share of the cells in those classes. measures_agree = no two "
                     f"measures differ in direction (differences under {DIRECTION_MIN_PCT:g}% count as none).")
    if design.exclude_failed_paper_fields:
        lines.append("Paper-method means leave out fields whose automatic threshold failed (Fields sheet: paper_ok = "
                     "False; nuclear mask above 60% or below 0.2% of the field, or target mask above 97% or below "
                     "0.5%).")
    lines += ["", "NOTES"]
    notes = list(exp.notes)
    if n_warned:
        notes.append(f"{n_warned} field(s) have warnings: see the warnings column of the Fields sheet.")
    lines += notes or ["none"]
    return "\n".join(lines)


def write_experiment(out: Path, exp: ExperimentSummary, field_rows: list[dict], cell_rows: list[dict],
                     design: ExperimentDesign, settings_rows: list[dict] | None = None, source: str = "",
                     errors: list[dict] | None = None) -> dict:
    """Tables, workbook and figures of an experiment summary; returns the files written."""
    files = {
        "summary": write_csv(out / "summary.csv", exp.overall, SUMMARY_FIRST),
        "per_condition": write_csv(out / "per_condition.csv", exp.conditions, COND_FIRST),
        "per_field": write_csv(out / "per_field.csv", field_rows, FIELD_FIRST),
    }
    if exp.comparisons:
        files["comparisons"] = write_csv(out / "comparisons.csv", exp.comparisons, COMP_FIRST)
    if exp.sensitivity:
        files["sensitivity"] = write_csv(out / "sensitivity.csv", exp.sensitivity, SENS_FIRST)
    if exp.shape:
        files["shape"] = write_csv(out / "shape.csv", exp.shape, SHAPE_FIRST)
    if cell_rows:
        files["per_cell"] = write_csv(out / "per_cell.csv", cell_rows, CELL_FIRST)
    n_warned = sum(1 for r in field_rows if str(r.get("warnings") or "").strip())

    def setting(key: str, default: str = "") -> str:
        return next((str(r[key]) for r in field_rows if str(r.get(key) or "").strip()), default)

    others = tuple(k for k in ("nc_raw", "nc_rolling_ball", "nc_ring", "nc_cell", "nc_territory")
                   if any(f"median_{k}" in r for r in field_rows))
    readme = readme_text(exp, design, len(field_rows), n_warned, source, setting("cytoplasm_region"),
                         setting("measure_on", "corrected"), others)
    cite = citation_text("translocation")
    sheets = {"Read me": [], "Summary": exp.overall, "Comparisons": exp.comparisons}
    if exp.sensitivity:
        sheets["Sensitivity"] = exp.sensitivity
    sheets["Conditions"] = exp.conditions
    if exp.shape:
        sheets["Shape"] = exp.shape
    sheets["Fields"] = field_rows
    if cell_rows:
        sheets["Cells"] = cell_rows
    if errors:
        sheets["Errors"] = errors
    if settings_rows:
        sheets["Settings"] = settings_rows
    sheets["How to cite"] = []
    if not exp.comparisons:
        sheets.pop("Comparisons")
    x = write_xlsx(out / "results.xlsx", sheets,
                   {"Summary": SUMMARY_FIRST, "Comparisons": COMP_FIRST, "Sensitivity": SENS_FIRST,
                    "Conditions": COND_FIRST, "Shape": SHAPE_FIRST, "Fields": FIELD_FIRST, "Cells": CELL_FIRST},
                   notes={"Read me": readme, "How to cite": cite})
    if x:
        files["excel"] = x
    (out / "CITATION.txt").write_text(cite, encoding="utf-8")
    files["citation"] = out / "CITATION.txt"
    try:
        f = experiment_figure(out / "summary.png", exp, field_rows, design.exclude_failed_paper_fields)
        if f:
            files["figure"] = f
        f = cells_figure(out / "cells.png", field_rows, cell_rows, exp.order, design.exclude_failed_paper_fields)
        if f:
            files["cells_figure"] = f
    except Exception as exc:  # noqa: BLE001 - a plotting failure must not lose the results
        if errors is not None:
            errors.append({"field": "", "error": f"figure failed: {exc}"})
    return files


# ---------------------------------------------------------------------- batch: translocation

SMALL_NUCLEI = 0.5  # a field whose nuclei are less than this x the run's median diameter is flagged
# a field rescued by the fallback threshold changes how the other fields are measured only if it holds at least this
# share of their median number of cells (not, for example, an empty field with a speck of debris)
SWITCH_MIN_CELLS = 0.25


def _cells(r: FieldResult) -> int:
    v = r.summary.get("n_cells_analysed")
    return int(v) if isinstance(v, (int, float)) and math.isfinite(v) else 0


def _names(subset: list[FieldResult], results: list[FieldResult], limit: int = 12) -> str:
    """The fields of ``subset``, e.g. "field 2 of vehicle in Rep 3"; the repetition when ``results`` has several."""
    several = len({r.repetition for r in results}) > 1

    def name(r: FieldResult) -> str:
        f = str(r.field_id)
        f = f if f.lower().startswith("field") else f"field {f}"
        f = f"{f} of {r.condition}" if r.condition else f
        return f"{f} in {r.repetition}" if several and r.repetition else f

    ids = [name(r) for r in subset]
    return "; ".join(ids[:limit]) + (f"; and {len(ids) - limit} more" if len(ids) > limit else "")


def _same_nuclei_everywhere(results: list[FieldResult], analysed: list[tuple[FieldSpec, str]],
                            analyse: Callable[..., FieldResult], settings: TranslocationSettings, errors: list[dict],
                            progress: Progress | None = None, cancel: Callable[[], bool] | None = None) -> list[str]:
    """Once one field needed the fallback nuclear threshold, find the nuclei of every field with it.

    Boundary 1 changes N/C, so a run that mixed the two thresholds would compare fields measured differently. The
    fields whose own threshold passed are analysed again with the fallback first (``results`` is updated in place); a
    field where the fallback fails keeps its own threshold and says so. A rescued field with almost no cells does not
    count (``SWITCH_MIN_CELLS``). Not for the paper method, whose ratio does not use these nuclei. Returns the notes for
    the Read me and settings.yaml.
    """
    fb = fallback_method(settings)
    t = settings.nuclear_threshold
    sigma0 = float(settings.segmentation_smoothing_px or 0)
    notes: list[str] = []
    rescued = [r for r in results if r.summary.get("segmentation_fallback")] if fb else []
    passed = [_cells(r) for r in results if r.summary.get("nuclear_threshold_failed") is False]
    ref = float(np.median(passed)) if passed else 0.0
    switch = [r for r in rescued if _cells(r) > 0 and _cells(r) >= SWITCH_MIN_CELLS * ref]
    if rescued and not switch:
        notes.append(f"'{fb}' found the nuclei in {len(rescued)} field(s) where '{t}' failed: "
                     f"{_names(rescued, results)}. They hold too few cells to change how the other fields are "
                     f"measured, which keep '{t}'.")
    if switch and settings.method != "paper":
        redo = [k for k, r in enumerate(results)
                if not r.summary.get("segmentation_fallback") and r.summary.get("nuclear_threshold_failed") is False]
        for j, k in enumerate(redo):
            if cancel and cancel():
                errors.append({"field": "", "error": "cancelled by user while the nuclei were found again with the "
                                                     "fallback threshold: the run mixes the two thresholds"})
                break
            spec, fid = analysed[k]
            if progress:
                progress(j, len(redo), f"{fid}: nuclei again with '{fb}'")
            try:
                r = analyse(spec, fid, prefer_fallback=True)
            except Exception as exc:  # noqa: BLE001 - keep the first result
                errors.append({"field": fid, "nuclear_file": spec.nuclear_path, "target_file": spec.target_path,
                               "error": f"analysis with the fallback threshold failed, first result kept: {exc}"})
                continue
            r.summary["nuclear_threshold_failed"] = False  # it passed in the first pass
            results[k] = r
        failed = [r for r in results if r.summary.get("nuclear_threshold_failed")]
        used = [r for r in results if r.summary.get("segmentation_fallback")]
        own = [r for r in results if r.summary.get("nuclear_threshold_failed") is False
               and not r.summary.get("segmentation_fallback")]
        where = "every field" if len(used) == len(results) else f"{len(used)} of the {len(results)} fields"
        notes.append(f"Nuclei (boundary 1): the nuclear threshold '{t}' (smoothing {sigma0:g} px) failed in "
                     f"{len(failed)} of {len(results)} fields: it lay in the background noise of the nuclear stain, or "
                     f"put almost none or more than half of the field in the nuclei. So that the fields are measured "
                     f"alike, the nuclei of {where} were found with '{fb}' on the stain smoothed with "
                     f"{fallback_smoothing(sigma0):g} px instead (Fields sheet: segmentation_method). To keep '{t}' in "
                     f"every field, turn the fallback off (nuclear_threshold_fallback: none).")
        if own:
            notes.append(f"'{fb}' failed in {len(own)} field(s) where '{t}' works, so they keep '{t}' and are measured "
                         f"unlike the rest: {_names(own, results)}.")
    lost = [r for r in results if r.summary.get("nuclear_threshold_failed")
            and not r.summary.get("segmentation_fallback")]
    if lost:
        notes.append(f"The nuclei could not be found reliably in {len(lost)} field(s): {_names(lost, results)}. "
                     "Their nuclear stain may be too dim: check their overlays before using them.")
    return notes


def _flag_small_nuclei(results: list[FieldResult]) -> list[str]:
    """Warn on fields whose nuclei are much smaller than in the rest of the run: the nuclear threshold has failed.

    A threshold that picks up noise turns the stain into specks a few pixels wide. The threshold check
    (``nuclear_threshold_check``) can miss this on a very dim, uneven stain; the specks' small diameter does not.
    """
    def diameter(r: FieldResult) -> float:
        v = r.summary.get("nucleus_diameter_px")
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) and v > 0 else math.nan

    vals = [d for d in map(diameter, results) if math.isfinite(d)]
    if len(vals) < 3:
        return []
    med = float(np.median(vals))
    small = [r for r in results if diameter(r) < SMALL_NUCLEI * med]
    for r in small:
        r.warnings.append(f"the nuclei found are small (diameter {diameter(r):.1f} px, against a median of "
                          f"{med:.1f} px in this run): the nuclear threshold has probably picked up noise; check the "
                          "overlay")
    # fields whose threshold failed outright have their own note (_same_nuclei_everywhere)
    small = [r for r in small if not (r.summary.get("nuclear_threshold_failed") and
                                      not r.summary.get("segmentation_fallback"))]
    if not small:
        return []
    return [f"The nuclei found in {len(small)} field(s) are less than half as wide as the median of the run "
            f"({med:.1f} px): {_names(small, results)}. Their nuclear threshold has probably picked up noise: check "
            "their overlays before using them."]


def run_translocation(
    specs: list[FieldSpec],
    settings: TranslocationSettings,
    out_dir: str | Path,
    progress: Progress | None = None,
    cancel: Callable[[], bool] | None = None,
    save_overlays: bool = True,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ov_dir = out / "overlays"
    if save_overlays:
        ov_dir.mkdir(exist_ok=True)
    results: list[FieldResult] = []
    analysed: list[tuple[FieldSpec, str]] = []  # (spec, field id) of each result
    errors: list[dict] = []
    n = len(specs)

    def analyse(spec: FieldSpec, fid: str, prefer_fallback: bool = False) -> FieldResult:
        nuc = load_image(spec.nuclear_path)
        tgt = nuc if spec.target_path == spec.nuclear_path else load_image(spec.target_path)
        r = analyse_field(nuc, tgt, settings, fid, spec.condition, keep_layers=save_overlays,
                          repetition=spec.repetition or "1", prefer_fallback=prefer_fallback)
        if save_overlays and r.layers is not None:
            save_png(ov_dir / f"{_safe(fid)}_{_safe(Path(spec.nuclear_path).stem)}_overlay.png",
                     translocation_overlay(r.layers, base="target"))
        r.layers = None
        return r

    cancelled = False
    for i, spec in enumerate(specs):
        if cancel and cancel():
            errors.append({"field": "", "error": "cancelled by user"})
            cancelled = True
            break
        fid = spec.field_id or f"field_{i + 1:03d}"
        if progress:
            progress(i, n, f"{fid}: {Path(spec.nuclear_path).name}")
        try:
            results.append(analyse(spec, fid))
            analysed.append((spec, fid))
        except Exception as exc:  # noqa: BLE001
            errors.append({"field": fid, "nuclear_file": spec.nuclear_path, "target_file": spec.target_path, "error": str(exc)})
    run_notes: list[str] = []
    if settings.method != "paper":  # the paper ratio does not use the individual nuclei
        if not cancelled:
            run_notes = _same_nuclei_everywhere(results, analysed, analyse, settings, errors, progress, cancel)
        run_notes += _flag_small_nuclei(results)
    if progress:
        progress(n, n, "writing results")
    design = ExperimentDesign.from_settings(settings)
    field_rows = []
    for r in results:
        row = dict(r.summary)
        row["warnings"] = " | ".join(r.warnings)
        field_rows.append(row)
    cell_rows = [c for r in results for c in r.cells]
    crit = (int(settings.fields_per_condition), int(settings.min_cells_per_condition))
    exp = summarise_experiment(field_rows, cell_rows, design, crit)
    exp.notes.extend(run_notes)
    hist_rows = []
    for r in results:
        h = getattr(r, "histograms", None)
        if not h:
            continue
        for x, a, b in zip(h["intensity"], h["nuclear_pct"], h["cytoplasm_pct"]):
            hist_rows.append({"field": r.field_id, "condition": r.condition, "repetition": r.repetition,
                              "intensity": float(x), "nuclear_frequency_pct": float(a),
                              "cytoplasmic_frequency_pct": float(b)})
    files = write_experiment(out, exp, field_rows, cell_rows, design, _settings_rows(settings), errors=errors)
    if hist_rows:
        files["histograms"] = write_csv(out / "histograms.csv", hist_rows)
    if errors:
        files["errors"] = write_csv(out / "errors.csv", errors)
    inputs = [{"field": s.field_id, "condition": s.condition, "repetition": s.repetition, "nuclear": s.nuclear_path,
               "target": s.target_path} for s in specs]
    files["settings"] = write_settings_yaml(out / "settings.yaml", "translocation", settings, inputs, notes=run_notes)
    try:
        f = histogram_figure(out / "histograms.png", condition_histograms(results))
        if f:
            files["histogram_figure"] = f
    except Exception as exc:  # noqa: BLE001
        errors.append({"field": "", "error": f"figure failed: {exc}"})
    return {"results": results, "errors": errors, "conditions": exp.conditions, "experiment": exp,
            "field_rows": field_rows, "out_dir": out, "files": files}


def combine_results(folders: list[str | Path], design: ExperimentDesign | None, out_dir: str | Path,
                    repetitions: list[str] | None = None) -> dict:
    """One experiment from result folders analysed separately (e.g. one per repetition)."""
    import yaml

    design = design or ExperimentDesign()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    exp, field_rows, cell_rows = combine_result_folders(folders, design, repetitions)
    source = "combined from " + ", ".join(Path(f).name for f in folders)
    errors: list[dict] = []
    files = write_experiment(out, exp, field_rows, cell_rows, design, source=source, errors=errors)
    if errors:
        files["errors"] = write_csv(out / "errors.csv", errors)
    doc = {"microscount_version": __version__, "analysis": "translocation",
           "combined_from": [str(Path(f).resolve()) for f in folders], "repetitions": repetitions,
           "design": design.to_dict()}
    with open(out / "combine.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
    files["settings"] = out / "combine.yaml"
    return {"experiment": exp, "conditions": exp.conditions, "field_rows": field_rows, "out_dir": out, "files": files,
            "errors": errors}

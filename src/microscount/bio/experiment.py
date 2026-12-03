"""Experiments: conditions, repetitions, a control and comparisons.

Each field gives a value per cell (N/C) and one value for the field: the median N/C of
its cells (per-cell protocol) or its paper-method ratio. Within each *repetition* (an
independent experiment) the fields are grouped by condition:

* condition value = mean ± SD of its field values (fields are technical replicates);
* fold change = condition value / the value of its reference condition in the same
  repetition (the control unless another reference is set);
* responders = share of cells above a percentile (default the 95th) of the control's
  cells in the same repetition, or above a fixed N/C when there is no control;
* comparisons A vs B within a repetition: difference of the means and Welch's t-test on
  the field values. This is exploratory: fields of one dish are not independent;
* across repetitions: mean ± SD of the repetition values and, for each comparison, the
  difference in every repetition, whether its direction agrees, and a paired t-test on
  the repetition values when there are at least three repetitions (the repetitions are
  the independent replicates).

Everything works on plain rows (dicts), so results saved by earlier runs can be combined
(``combine_result_folders``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from .pairing import condition_key

NAN = math.nan


@dataclass
class ExperimentDesign:
    control: str = ""  # control condition: responder cut-off, default reference and comparisons
    references: dict = field(default_factory=dict)  # condition -> reference condition for its fold change
    comparisons: list = field(default_factory=list)  # [[A, B], ...]; empty = every condition vs the control
    order: list = field(default_factory=list)  # condition order in tables and figures
    responder_percentile: float | None = 95.0  # of the control's cells; None/0 = fixed cut-off
    responder_ratio: float | None = 1.0  # fixed N/C cut-off without a control
    exclude_failed_paper_fields: bool = True  # leave fields whose automatic threshold failed out of paper means

    @classmethod
    def from_settings(cls, s) -> "ExperimentDesign":
        return cls(
            control=getattr(s, "control_condition", "") or "",
            references=dict(getattr(s, "fold_references", {}) or {}),
            comparisons=[list(c) for c in (getattr(s, "comparisons", []) or [])],
            order=list(getattr(s, "condition_order", []) or []),
            responder_percentile=getattr(s, "responder_percentile", 95.0),
            responder_ratio=getattr(s, "responder_ratio", 1.0),
            exclude_failed_paper_fields=bool(getattr(s, "exclude_failed_paper_fields", True)),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentDesign":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass
class ExperimentSummary:
    conditions: list[dict]  # one row per repetition and condition
    comparisons: list[dict]  # one row per repetition and comparison, then one "all repetitions" row each
    overall: list[dict]  # one row per condition across repetitions
    order: list[str]
    repetitions: list[str]
    measure: str  # what the field value is
    notes: list[str]
    shape: list[dict] = field(default_factory=list)  # cell shape per repetition and condition (per-cell protocol)
    sensitivity: list[dict] = field(default_factory=list)  # each comparison with the other measures of N/C


# ---------------------------------------------------------------------- helpers (shared with other modules)

from ..core.experiment import (  # noqa: E402
    describe as _stats, mean_sd as _mean_sd, order_groups as order_conditions, order_repetitions, paired as _paired,
    paired_log as _paired_log, read_csv as _read_csv, signed_pct as _signed_pct, to_float as _f, truthy as _true,
    welch as _welch,
)

# the other measures of N/C a per-cell run may hold: field column -> column suffix in the Sensitivity sheet
OTHER_MEASURES = {"median_nc_raw": "raw", "median_nc_rolling_ball": "rolling_ball", "median_nc_ring": "ring",
                  "median_nc_cell": "cell", "median_nc_territory": "territory"}
SHAPE_CHANGE = 0.2  # a condition whose median cell (or nucleus) area differs from its reference by more is noted
SIZE_BINS = 5  # size-matched comparison: at most this many classes of cell area (quantiles of both conditions' cells)
SIZE_MIN_CELLS = 10  # cells each condition needs in a size class for the class to count
SIZE_CELLS_PER_BIN = 25  # fewer classes for fewer cells: one class per this many cells of the smaller condition


def _rep_name(rep: str) -> str:
    """A repetition as text: "repetition 2" for a bare number, else its own label (e.g. "Rep 3")."""
    return f"repetition {rep}" if str(rep)[:1].isdigit() else str(rep)


def _median_of(cells: list[dict], key: str) -> float:
    v = [x for x in (_f(c.get(key)) for c in cells) if math.isfinite(x)]
    return float(np.median(v)) if v else NAN


def _size_key(*groups: list[dict]) -> str:
    """The size every cell of the groups has: the cell area (whole-cell outlines), else the nucleus area."""
    every = [c for g in groups for c in g]
    if every and all(math.isfinite(_f(c.get("cell_area_px"))) and _f(c.get("cell_area_px")) > 0 for c in every):
        return "cell_area_px"
    return "nucleus_area_px"


def size_matched_ratio(cells_a: list[dict], cells_b: list[dict], key: str = "") -> tuple[float, float]:
    """N/C of b against a for cells of matched size: (ratio, share of the cells compared).

    The cells of both conditions are split into classes of log area (quantiles of the pooled cells): ``SIZE_BINS``,
    or one per ``SIZE_CELLS_PER_BIN`` cells of the smaller condition, but at least two. In every class with at least
    ``SIZE_MIN_CELLS`` cells of each condition, the log ratio of the median N/C is taken, and the classes are
    averaged weighted by the smaller of their two cell counts.
    """
    key = key or _size_key(cells_a, cells_b)

    def arrays(cells):
        v = np.array([(_f(c.get("nc_ratio")), _f(c.get(key))) for c in cells], dtype=np.float64).reshape(-1, 2)
        v = v[np.isfinite(v).all(axis=1) & (v[:, 0] > 0) & (v[:, 1] > 0)]
        return v[:, 0], np.log(v[:, 1])

    nc_a, la = arrays(cells_a)
    nc_b, lb = arrays(cells_b)
    if min(la.size, lb.size) < 2 * SIZE_MIN_CELLS:
        return NAN, NAN
    bins = int(min(SIZE_BINS, max(2, min(la.size, lb.size) // SIZE_CELLS_PER_BIN)))
    edges = np.quantile(np.concatenate([la, lb]), np.linspace(0, 1, bins + 1))
    ka = np.clip(np.searchsorted(edges, la, side="right") - 1, 0, bins - 1)
    kb = np.clip(np.searchsorted(edges, lb, side="right") - 1, 0, bins - 1)
    num = den = used = 0.0
    for k in range(bins):
        ia, ib = ka == k, kb == k
        if ia.sum() >= SIZE_MIN_CELLS and ib.sum() >= SIZE_MIN_CELLS:
            w = float(min(ia.sum(), ib.sum()))
            num += w * (math.log(float(np.median(nc_b[ib]))) - math.log(float(np.median(nc_a[ia]))))
            den += w
            used += float(ia.sum() + ib.sum())
    if den == 0:
        return NAN, 0.0
    return math.exp(num / den), used / (la.size + lb.size)


# ---------------------------------------------------------------------- summary


def summarise_experiment(field_rows: list[dict], cell_rows: list[dict] | None,
                         design: ExperimentDesign | None = None, criteria: tuple[int, int] = (5, 500)) -> ExperimentSummary:
    """Condition values per repetition, fold changes, responders and comparisons."""
    design = design or ExperimentDesign()
    cell_rows = cell_rows or []
    notes: list[str] = []
    for r in field_rows:
        r.setdefault("repetition", "1")
        if not str(r.get("repetition", "")).strip():
            r["repetition"] = "1"
    names = [str(r.get("condition") or "(none)") for r in field_rows]
    order = order_conditions(names, design.order or ([design.control] if design.control else []))  # control first
    canon = {condition_key(c): c for c in order}

    def canon_of(name) -> str:
        return canon.get(condition_key(str(name or "(none)")), str(name or "(none)"))

    reps = order_repetitions([str(r["repetition"]) for r in field_rows])
    per_cell = any(math.isfinite(_f(r.get("median_nc"))) for r in field_rows) or bool(cell_rows)
    measure = "median N/C of the cells in each field" if per_cell else "paper-method N/C of each field"
    control = canon.get(condition_key(design.control), "") if design.control else ""
    if design.control and not control:
        notes.append(f"control condition '{design.control}' not found; no fold changes against it, no responder cut-off")

    # index rows
    F: dict[tuple[str, str], list[dict]] = {}
    for r in field_rows:
        F.setdefault((str(r["repetition"]), canon_of(r.get("condition"))), []).append(r)
    field_rep = {str(r.get("field")): str(r["repetition"]) for r in field_rows}
    C: dict[tuple[str, str], list[dict]] = {}
    for c in cell_rows:
        if not _true(c.get("included", True)):
            continue
        rep = str(c.get("repetition") or field_rep.get(str(c.get("field")), "1") or "1")
        C.setdefault((rep, canon_of(c.get("condition"))), []).append(c)

    def field_values(rows) -> list[float]:
        if per_cell:
            return [_f(r.get("median_nc")) for r in rows]
        return [_f(r.get("paper_ratio")) for r in rows
                if not design.exclude_failed_paper_fields or _true(r.get("paper_ok", True))]

    # responder cut-off per repetition
    cutoffs: dict[str, tuple[float, str]] = {}
    for rep in reps:
        cut, rule = NAN, ""
        if per_cell and control and design.responder_percentile:
            v = [_f(c.get("nc_ratio")) for c in C.get((rep, control), [])]
            v = [x for x in v if math.isfinite(x)]
            if v:
                cut = float(np.percentile(v, float(design.responder_percentile)))
                rule = f"above the {float(design.responder_percentile):g}th percentile of {control} (N/C {cut:.3g})"
        if not math.isfinite(cut) and per_cell and design.responder_ratio:
            cut, rule = float(design.responder_ratio), f"N/C above {float(design.responder_ratio):g}"
        cutoffs[rep] = (cut, rule)

    # ---- per repetition and condition
    rows: list[dict] = []
    value: dict[tuple[str, str], float] = {}
    for rep in reps:
        for cond in order:
            fr = F.get((rep, cond))
            if not fr:
                continue
            row = {"repetition": rep, "condition": cond, "n_fields": len(fr)}
            nuclei = int(sum(int(_f(r.get("nuclei_count")) or 0) for r in fr if math.isfinite(_f(r.get("nuclei_count")))))
            row["nuclei_count"] = nuclei
            paper_all = [_f(r.get("paper_ratio")) for r in fr]
            ok = [_true(r.get("paper_ok", True)) for r in fr]
            paper_use = [p for p, g in zip(paper_all, ok) if g or not design.exclude_failed_paper_fields]
            m, sd, sem = _mean_sd(paper_use)
            row.update(paper_ratio_mean=m, paper_ratio_sd=sd, paper_ratio_sem=sem,
                       paper_fields_used=sum(1 for p in paper_use if math.isfinite(p)),
                       paper_fields_excluded=sum(1 for g in ok if not g) if design.exclude_failed_paper_fields else 0)
            want_f, want_c = criteria
            crit = []
            if len(fr) < want_f:
                crit.append(f"{len(fr)} field(s): the paper analysed {want_f} per condition")
            if nuclei < want_c:
                crit.append(f"about {nuclei} nuclei: the paper required at least {want_c} cells")
            row["criteria_notes"] = "; ".join(crit)
            if per_cell:
                cells = C.get((rep, cond), [])
                nc = [_f(c.get("nc_ratio")) for c in cells]
                row["n_cells"] = len(cells)
                row.update(_stats(nc, "nc"))
                cn = _stats([_f(c.get("cn_ratio")) for c in cells], "cn")
                row.update({k: v for k, v in cn.items() if k.startswith(("median", "mean"))})
                row["mean_nuc_corr"] = _mean_sd([_f(c.get("nuc_corr")) for c in cells])[0]
                row["mean_cyto_corr"] = _mean_sd([_f(c.get("cyto_corr")) for c in cells])[0]
                m, sd, sem = _mean_sd(field_values(fr))
                row.update(field_median_nc_mean=m, field_median_nc_sd=sd, field_median_nc_sem=sem)
                cut, rule = cutoffs[rep]
                finite = [x for x in nc if math.isfinite(x)]
                row["responder_fraction"] = float(np.mean([x > cut for x in finite])) if finite and math.isfinite(cut) else NAN
                row["responder_cutoff"] = cut
                row["responder_rule"] = rule
                value[(rep, cond)] = row["field_median_nc_mean"]
            else:
                value[(rep, cond)] = row["paper_ratio_mean"]
            rows.append(row)

    # fold changes against each condition's reference
    refs = {condition_key(k): v for k, v in (design.references or {}).items()}
    for row in rows:
        ref_name = refs.get(condition_key(row["condition"])) or control
        ref = canon.get(condition_key(ref_name), "") if ref_name else ""
        row["fold_reference"] = ref
        v, rv = value.get((row["repetition"], row["condition"]), NAN), value.get((row["repetition"], ref), NAN)
        row["fold_change"] = v / rv if ref and math.isfinite(v) and math.isfinite(rv) and rv != 0 else NAN

    # ---- comparisons
    pairs = [tuple(c[:2]) for c in design.comparisons if len(c) >= 2]
    if not pairs and control:
        pairs = [(control, c) for c in order if c != control]
    fold = {(r["repetition"], r["condition"]): r["fold_change"] for r in rows}
    ref_of: dict[str, str] = {}
    for r in rows:
        ref_of.setdefault(r["condition"], r["fold_reference"])
    comp_rows: list[dict] = []
    found: list[tuple[str, str]] = []
    for a_name, b_name in pairs:
        a, b = canon.get(condition_key(a_name)), canon.get(condition_key(b_name))
        if not a or not b:
            notes.append(f"comparison {a_name} vs {b_name}: condition not found")
            continue
        found.append((a, b))
        # both conditions against their own references (e.g. drug + stimulus vs drug, vehicle + stimulus vs vehicle):
        # the ratio of their fold changes says whether the drug changes the response
        ra, rb = ref_of.get(a, ""), ref_of.get(b, "")
        of_folds = bool(ra and rb and len({a, b, ra, rb}) == 4)
        per_rep = []
        for rep in reps:
            fa, fb = F.get((rep, a)), F.get((rep, b))
            if not fa or not fb:
                continue
            va, vb = field_values(fa), field_values(fb)
            ma, mb = _mean_sd(va)[0], _mean_sd(vb)[0]
            t, p = _welch(va, vb)
            d = mb - ma if math.isfinite(ma) and math.isfinite(mb) else NAN
            pct = 100 * (mb / ma - 1) if math.isfinite(d) and ma != 0 else NAN
            row = {"repetition": rep, "condition_a": a, "condition_b": b, "n_a": len(va), "n_b": len(vb),
                   "mean_a": ma, "mean_b": mb, "difference": d, "difference_pct": pct,
                   "ratio": mb / ma if math.isfinite(d) and ma > 0 else NAN, "welch_t": t, "welch_p": p,
                   "test": "Welch t-test on field values (exploratory: fields are not independent experiments)"}
            fa_, fb_ = (fold.get((rep, a), NAN), fold.get((rep, b), NAN)) if of_folds else (NAN, NAN)
            if of_folds:
                row.update(fold_reference_a=ra, fold_reference_b=rb, fold_change_a=fa_, fold_change_b=fb_,
                           fold_ratio=fb_ / fa_ if math.isfinite(fa_) and math.isfinite(fb_) and fa_ > 0 else NAN)
            comp_rows.append(row)
            per_rep.append((rep, ma, mb, pct, fa_, fb_))
        if len(reps) > 1 and per_rep:
            ma = [x[1] for x in per_rep]
            mb = [x[2] for x in per_rep]
            pcts = [x[3] for x in per_rep if math.isfinite(x[3])]
            t, p = _paired(ma, mb)
            lg = _paired_log(ma, mb)
            same = len({math.copysign(1, x) for x in pcts if x != 0}) <= 1 if pcts else False
            row = {
                "repetition": "all", "condition_a": a, "condition_b": b, "n_repetitions": len(per_rep),
                "mean_a": _mean_sd(ma)[0], "mean_b": _mean_sd(mb)[0],
                "difference_pct": float(np.mean(pcts)) if pcts else NAN,
                "per_repetition": "; ".join(f"{x[0]}: {_signed_pct(x[3])}" for x in per_rep),
                "same_direction": same, "paired_t": t, "paired_p": p,
                "ratio": lg["ratio"], "ratio_ci_low": lg["ci_low"], "ratio_ci_high": lg["ci_high"],
                "paired_p_log": lg["p"],
                "test": "paired t-test on the repetition values (and on their logarithms)" if math.isfinite(p) else
                        "at least 3 repetitions are needed for a test across repetitions",
            }
            if of_folds:
                fl = _paired_log([x[4] for x in per_rep], [x[5] for x in per_rep])
                row.update(fold_reference_a=ra, fold_reference_b=rb, fold_ratio=fl["ratio"],
                           fold_ratio_ci_low=fl["ci_low"], fold_ratio_ci_high=fl["ci_high"], fold_ratio_p=fl["p"])
            comp_rows.append(row)

    # ---- across repetitions
    overall: list[dict] = []
    for cond in order:
        rr = [r for r in rows if r["condition"] == cond]
        if not rr:
            continue
        vals = [value.get((r["repetition"], cond), NAN) for r in rr]
        m, sd, sem = _mean_sd(vals)
        o = {"condition": cond, "n_repetitions": len(rr), "n_fields": sum(r["n_fields"] for r in rr),
             "mean": m, "sd": sd, "sem": sem}
        if per_cell:
            o["n_cells"] = sum(r.get("n_cells", 0) for r in rr)
        for r, v in zip(rr, vals):
            o[f"repetition {r['repetition']}"] = v
        o["fold_change_mean"] = _mean_sd([r["fold_change"] for r in rr])[0]
        o["fold_reference"] = rr[0]["fold_reference"]
        if per_cell:
            o["responder_fraction_mean"] = _mean_sd([r.get("responder_fraction", NAN) for r in rr])[0]
        o["paper_ratio_mean"] = _mean_sd([r["paper_ratio_mean"] for r in rr])[0]
        overall.append(o)
    if len(reps) < 3 and len(reps) > 1:
        notes.append(f"{len(reps)} repetitions: differences are reported per repetition; a test across repetitions "
                     "needs at least 3")
    shape: list[dict] = []
    sensitivity: list[dict] = []
    if per_cell and C:
        shape = _shape_table(C, reps, order, ref_of, notes)
        sensitivity = _sensitivity(found, reps, F, C, notes)
    return ExperimentSummary(rows, comp_rows, overall, order, reps, measure, notes, shape, sensitivity)


def _shape_table(C: dict, reps: list[str], order: list[str], ref_of: dict, notes: list[str]) -> list[dict]:
    """Median cell shape per repetition and condition, against the condition's reference; notes size changes."""
    rows: list[dict] = []
    by: dict[tuple[str, str], dict] = {}
    for rep in reps:
        for cond in order:
            cells = C.get((rep, cond))
            if not cells:
                continue
            row = {"repetition": rep, "condition": cond, "n_cells": len(cells),
                   "median_cell_area_px": _median_of(cells, "cell_area_px"),
                   "median_nucleus_area_px": _median_of(cells, "nucleus_area_px"),
                   "median_neighbours": _median_of(cells, "neighbours"),
                   "median_nucleus_solidity": _median_of(cells, "nucleus_solidity"),
                   "median_circularity": _median_of(cells, "circularity")}
            by[(rep, cond)] = row
            rows.append(row)
    changed: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
    for row in rows:
        ref = ref_of.get(row["condition"], "")
        row["reference"] = ref if ref != row["condition"] else ""
        r0 = by.get((row["repetition"], ref)) if row["reference"] else None
        for k, out in (("median_cell_area_px", "cell_area_vs_reference"),
                       ("median_nucleus_area_px", "nucleus_area_vs_reference")):
            x, x0 = row[k], (r0 or {}).get(k, NAN)
            row[out] = x / x0 if math.isfinite(x) and math.isfinite(x0) and x0 > 0 else NAN
        what = "cell" if math.isfinite(row["cell_area_vs_reference"]) else "nucleus"
        x = row[f"{what}_area_vs_reference"]
        if math.isfinite(x):
            changed.setdefault((row["condition"], ref, what), []).append((row["repetition"], x))
    for (cond, ref, what), xs in changed.items():
        if any(abs(x - 1) > SHAPE_CHANGE for _, x in xs):
            each = ", ".join(f"{x:.2f}× in {_rep_name(rep)}" for rep, x in xs)
            notes.append(f"Cell size: the median {what} area of {cond} is {each} that of {ref}. Cell size by itself "
                         "can change N/C (through cell thickness, and how much thin cell edge the cytoplasm holds): "
                         "see the size-matched comparisons in the Sensitivity sheet.")
    return rows


SENSITIVITY_LABELS = {"difference_pct": "main measure", "difference_pct_raw": "raw intensities",
                      "difference_pct_rolling_ball": "after the rolling ball",
                      "difference_pct_ring": "perinuclear ring", "difference_pct_cell": "whole cell",
                      "difference_pct_territory": "territory", "difference_pct_size_matched": "cells of matched size"}
DIRECTION_MIN_PCT = 2.0  # a smaller difference has no direction when the measures are compared


def _sensitivity(pairs: list[tuple[str, str]], reps: list[str], F: dict, C: dict, notes: list[str]) -> list[dict]:
    """Each comparison with every measure of N/C the run holds, and for cells of matched size."""
    keys = [k for k in OTHER_MEASURES if any(math.isfinite(_f(r.get(k))) for fr in F.values() for r in fr)]
    cols = ["difference_pct"] + [f"difference_pct_{OTHER_MEASURES[k]}" for k in keys] + ["difference_pct_size_matched"]

    def agree(row: dict) -> bool:
        signs = {math.copysign(1, row[c]) for c in cols
                 if math.isfinite(row.get(c, NAN)) and abs(row[c]) >= DIRECTION_MIN_PCT}
        return len(signs) <= 1

    out: list[dict] = []
    for a, b in pairs:
        per: list[dict] = []
        for rep in reps:
            fa, fb = F.get((rep, a)), F.get((rep, b))
            if not fa or not fb:
                continue
            row = {"repetition": rep, "condition_a": a, "condition_b": b}
            for key, col in [("median_nc", "difference_pct")] + [(k, f"difference_pct_{OTHER_MEASURES[k]}")
                                                                 for k in keys]:
                ma = _mean_sd([_f(r.get(key)) for r in fa])[0]
                mb = _mean_sd([_f(r.get(key)) for r in fb])[0]
                row[col] = 100 * (mb / ma - 1) if math.isfinite(ma) and math.isfinite(mb) and ma > 0 else NAN
            ca, cb = C.get((rep, a), []), C.get((rep, b), [])
            sk = _size_key(ca, cb)
            ratio, share = size_matched_ratio(ca, cb, sk)
            row["difference_pct_size_matched"] = 100 * (ratio - 1) if math.isfinite(ratio) else NAN
            row["size_matched_share"] = share
            sa, sb = _median_of(ca, sk), _median_of(cb, sk)
            row["size_ratio"] = sb / sa if math.isfinite(sa) and math.isfinite(sb) and sa > 0 else NAN
            row["size_measure"] = "cell area" if sk == "cell_area_px" else "nucleus area"
            row["measures_agree"] = agree(row)
            per.append(row)
        out.extend(per)
        if len(per) > 1:
            row = {"repetition": "all", "condition_a": a, "condition_b": b}
            for c in cols + ["size_ratio", "size_matched_share"]:
                v = [r[c] for r in per if math.isfinite(r.get(c, NAN))]
                row[c] = float(np.mean(v)) if v else NAN
            row["size_measure"] = per[0]["size_measure"]
            row["measures_agree"] = agree(row)
            out.append(row)
            per = per + [row]
        split = [r for r in per if not r["measures_agree"]]
        if split:
            each = "; ".join(
                ("across repetitions" if r["repetition"] == "all" else _rep_name(r["repetition"])) + ": " + ", ".join(
                    f"{SENSITIVITY_LABELS[c]} {_signed_pct(r[c])}" for c in cols if math.isfinite(r.get(c, NAN)))
                for r in split)
            notes.append(f"{b} vs {a}: the direction of the difference depends on how N/C is measured ({each}). "
                         "See the Sensitivity sheet.")
    return out


# ---------------------------------------------------------------------- saved results


def load_result_folder(folder: str | Path, repetition: str | None = None) -> tuple[list[dict], list[dict]]:
    """Field and cell rows of a MicrosCount result folder (``per_field.csv``, ``per_cell.csv``)."""
    folder = Path(folder)
    fr = _read_csv(folder / "per_field.csv")
    cr = _read_csv(folder / "per_cell.csv") if (folder / "per_cell.csv").exists() else []
    for rows in (fr, cr):
        for r in rows:
            if repetition is not None:
                r["repetition"] = repetition
            elif not str(r.get("repetition", "")).strip():
                r["repetition"] = "1"
    return fr, cr


def segmentation_methods(folder: str | Path, field_rows: list[dict]) -> dict[str, int]:
    """How the nuclei of a per-cell result folder were found: {"<threshold>, smoothing <sigma> px": fields}.

    Read from the Fields table (MicrosCount 0.5.2 and later), else from the folder's settings.yaml, where every field
    used the one nuclear threshold. Empty for the paper method or when it cannot be told.
    """
    rows = [r for r in field_rows if str(r.get("method") or "").strip() != "paper"]
    if not rows:
        return {}
    out: dict[str, int] = {}
    for r in rows:
        m = str(r.get("segmentation_method") or "").strip()
        if m:
            out[m] = out.get(m, 0) + 1
    if out:
        return out
    try:
        from ..core.report import read_settings_yaml

        s = read_settings_yaml(Path(folder) / "settings.yaml").get("settings") or {}
        return {f"{s['nuclear_threshold']}, smoothing {float(s['segmentation_smoothing_px'] or 0):g} px": len(rows)}
    except Exception:  # noqa: BLE001 - no or an older settings file
        return {}


def combine_result_folders(folders: list[str | Path], design: ExperimentDesign | None = None,
                           repetitions: list[str] | None = None) -> tuple[ExperimentSummary, list[dict], list[dict]]:
    """Summarise several result folders (e.g. one per repetition) as one experiment."""
    from ..core.experiment import combine_repetitions

    folders = [Path(f) for f in folders]
    loaded = [load_result_folder(f) for f in folders]
    # before combine_repetitions, which may relabel the repetitions in the rows
    seg = [(f.name, segmentation_methods(f, fr)) for f, (fr, _) in zip(folders, loaded)]
    notes = combine_repetitions(folders, [fr for fr, _ in loaded], [cr for _, cr in loaded], "condition", repetitions,
                                "field")
    if len({m for _, ms in seg for m in ms}) > 1:
        each = "; ".join(f"{name}: " + ", ".join(f"{m} ({k} field{'s' if k != 1 else ''})" for m, k in ms.items())
                         for name, ms in seg if ms)
        notes.append(f"The nuclei (boundary 1) were not all found alike ({each}). Boundary 1 changes N/C, so these "
                     "fields are not measured alike: analyse the folders in one run, where the fields share the "
                     "nuclear threshold, or with the same threshold settings.")
    all_f = [r for fr, _ in loaded for r in fr]
    all_c = [r for _, cr in loaded for r in cr]
    exp = summarise_experiment(all_f, all_c, design)
    exp.notes[:0] = notes
    return exp, all_f, all_c

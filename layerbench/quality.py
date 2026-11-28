"""Image quality screening for optical inspection scan images and on-site camera checks."""

from itertools import product

import numpy as np
from scipy import ndimage

from .colour import robust_location, luminance_from_frame
from .cover import area_mm2, summaries
from .spatial import read_polygon
from .values import InputError, integer, mapping, member, rounded, sequence, value_range


def item_statistics(values, min_count):
    if len(values) < min_count:
        return {"valid": False, "median": None, "noise": None, "measured_range": None}
    centre, noise = robust_location(values)
    low, high = np.percentile(values, (5, 95))
    return {"valid": True, "median": rounded(centre), "noise": rounded(noise), "measured_range": rounded(high - low)}


def uniform_blocks(shape, width):
    row_edges = list(range(0, shape[0], width)) + [shape[0]]
    column_edges = list(range(0, shape[1], width)) + [shape[1]]
    for (top, bottom), (left, right) in product(zip(row_edges[:-1], row_edges[1:]), zip(column_edges[:-1], column_edges[1:])):
        yield slice(top, bottom), slice(left, right)


def flatness_grid(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    luminance, valid = luminance_from_frame(frame)
    samples = luminance[selected & valid]
    if len(samples) < 10:
        raise InputError("Choose a check target with at least ten measured pixels.")
    width = integer(params.get("cell_px", 24), "Grid cell size (pixels)", 8, 100)
    limit_c = value_range(params.get("maximum_deviation", .09), "Allowed difference from field median", .002, 1)
    min_support = value_range(params.get("coverage", 0.75), "Grid cell minimum coverage", 0.05, 1)
    median, dispersion = robust_location(samples)
    band = limit_c
    ceiling = value_range(params.get("tail_ceiling", .2), "Largest permitted tail fraction", 0, 1)
    preferred = member(params.get("reference_choice", "fewest_tails"), ("fewest_tails", "most_measured"),
                       "Preferred reference cell")
    report = []
    highlights = np.zeros(frame.shape, dtype=bool)
    checked = np.zeros(frame.shape, dtype=bool)
    deviations = np.full(frame.shape, np.nan, dtype=float)
    inside = np.zeros(frame.shape, dtype=bool)
    unqualified = 0
    for row, col in uniform_blocks(frame.shape, width):
        measured = selected[row, col] & valid[row, col]
        count = int(selected[row, col].sum())
        if count == 0:
            continue
        values = luminance[row, col][measured]
        coverage = len(values) / count
        qualified = coverage >= min_support and len(values) >= 4
        stat = item_statistics(values, 4)
        cell_median = stat["median"] if qualified else None
        low = cell_median - band if qualified else None
        high = cell_median + band if qualified else None
        if not qualified:
            unqualified += 1
            report.append(
                {
                    "box": [col.start, row.start, col.stop, row.stop], "measured": len(values), "requested": count,
                    "coverage": round(coverage, 4), "median": None, "difference": None,
                    "scatter": None, "interval_low": None, "interval_high": None,
                    "below_interval": None, "above_interval": None,
                    "lower_tail": None, "upper_tail": None, "largest_tail": None,
                    "within_interval": None, "larger_tail_side": None, "decision": "need retake",
                }
            )
            continue
        block = luminance[row, col]
        below = int(np.count_nonzero(values < low))
        above = int(np.count_nonzero(values > high))
        lower_tail = below / len(values)
        upper_tail = above / len(values)
        largest_tail = max(lower_tail, upper_tail)
        references = measured & (low <= block) & (block <= high)
        checked[row, col] = measured
        deviations[row, col][measured] = block[measured] - median
        inside[row, col] = references
        if largest_tail > ceiling:
            highlights[row, col] = measured
        report.append(
            {
                "box": [col.start, row.start, col.stop, row.stop], "measured": len(values), "requested": count,
                "coverage": round(coverage, 4), "median": cell_median, "difference": rounded(cell_median - median),
                "scatter": stat["noise"], "interval_low": rounded(low), "interval_high": rounded(high),
                "below_interval": below, "above_interval": above,
                "lower_tail": rounded(lower_tail, 5), "upper_tail": rounded(upper_tail, 5),
                "largest_tail": rounded(largest_tail, 5), "within_interval": int(references.sum()),
                "larger_tail_side": "brighter" if upper_tail >= lower_tail else "darker",
                "decision": "uneven" if largest_tail > ceiling else "comparable",
            }
        )
    usable = [item for item in report if item["decision"] == "comparable"]
    if usable:
        if preferred == "most_measured":
            choice = max(usable, key=lambda item: (item["measured"], -item["largest_tail"], item["box"][1], item["box"][0]))
        else:
            choice = min(usable, key=lambda item: (item["largest_tail"], -item["measured"], item["box"][1], item["box"][0]))
    else:
        choice = None
    references = np.zeros(frame.shape, dtype=bool)
    if choice is not None:
        top, left, bottom, right = choice["box"][1], choice["box"][0], choice["box"][3], choice["box"][2]
        references[top:bottom, left:right] = inside[top:bottom, left:right]
    chosen = int(references.sum())
    top = sorted(report, key=lambda item: (item["difference"] is not None, abs(item["difference"] or 0)), reverse=True)
    return {
        "title": "Flat target consistency",
        "annotation": vertices.tolist(),
        "statistics": {
            "field_median": rounded(median), "field_mad": rounded(dispersion),
            "checked_pixels": int(checked.sum()), "uneven_pixels": int(highlights.sum()),
            "unusable_cells": unqualified,
            "usable_cells": len(usable), "preferred_reference": preferred,
            "reference_cell": choice["box"] if choice else None,
            "reference_largest_tail": choice["largest_tail"] if choice else None,
            "reference_interval": [choice["interval_low"], choice["interval_high"]] if choice else None,
            "reference_pixels": chosen,
        },
        "reference": {
            "box": choice["box"] if choice else None,
            "cell": [choice["box"][0], choice["box"][1]] if choice else None,
            "measured": choice["measured"] if choice else None,
            "largest_tail": choice["largest_tail"] if choice else None,
            "interval": [choice["interval_low"], choice["interval_high"]] if choice else None,
            "pixels": int(references.sum()),
            "grid": list(frame.shape), "scale_mm": frame.metadata.mm_per_pixel,
        },
        "cells": top[:120],
        "legend": "Each cell compares its own median with a fixed light band; the saved reference cell and its in-band measured pixels are kept for the paired review.",
    }, {
        "main": deviations, "support": checked, "uncertain": highlights,
        "selection": references,
    }


def saved_reference(frame, payload):
    """Read the chosen reference cell and its original light interval from a saved flatness report."""
    record = mapping(payload, "Saved reference cell")
    if record.get("grid") != list(frame.shape):
        raise InputError("Choose the saved reference on this capture's detector grid.")
    if abs(value_range(record.get("scale_mm"), "Saved reference pixel spacing", .001, 10) / frame.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Keep the pixel spacing of the saved reference capture.")
    box = [integer(item, "Saved reference cell edge", 0, max(frame.shape))
           for item in sequence(record.get("box"), "Saved reference cell", 4, 4)]
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        raise InputError("The saved reference cell has no detector pixels.")
    interval = record.get("interval")
    if interval is None:
        raise InputError("The saved reference cell has no original light interval.")
    low, high = [value_range(item, "Saved reference light interval", -2, 2)
                 for item in sequence(interval, "Saved reference light interval", 2, 2)]
    if high < low:
        raise InputError("The saved reference light interval is reversed.")
    return box, low, high


def _normalised_variance(data, support, window):
    weighted = np.where(support, data, 0)
    mean = ndimage.uniform_filter(weighted, size=window, mode="constant")
    square = ndimage.uniform_filter(weighted ** 2, size=window, mode="constant")
    keep = ndimage.uniform_filter(support.astype(float), size=window, mode="constant")
    average = np.divide(mean, keep, out=np.zeros_like(mean), where=keep > 0.01)
    energy = np.divide(square, keep, out=np.zeros_like(square), where=keep > 0.01)
    variance = np.maximum(0, energy - average ** 2)
    return np.sqrt(variance), keep


def _laplacian_magnitude(lights, support):
    stencil = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    fully_sampled = ndimage.convolve(support.astype(int), stencil, mode="constant") == 5
    laplace_stencil = stencil.copy()
    laplace_stencil[1, 1] = -4
    laplace = ndimage.convolve(np.where(support, lights, 0), laplace_stencil, mode="nearest")
    return np.abs(laplace), fully_sampled


def focus_grid(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    detail_min = value_range(params.get("minimum_structure", .025), "Minimum detail contrast", .002, 1)
    width = integer(params.get("cell_px", 32), "Focus tile size", 12, 120)
    limit = value_range(params.get("minimum_ratio", 0.09), "Minimum relative sharpness", 0.01, 0.8)
    light, valid = luminance_from_frame(frame)
    local_spread, filled = _normalised_variance(light, valid, 5)
    curvature, fully_sampled = _laplacian_magnitude(light, valid)
    measured = valid & selected & (filled > 0.92) & fully_sampled
    informative = measured & (local_spread >= detail_min)
    output = np.full(frame.shape, np.nan)
    np.divide(curvature, local_spread, out=output, where=informative)
    low = np.zeros(frame.shape, dtype=bool)
    rows = []
    for ys, xs in uniform_blocks(frame.shape, width):
        in_tile = informative[ys, xs]
        seen = int(in_tile.sum())
        if not np.any(selected[ys, xs]):
            continue
        sample = output[ys, xs][in_tile]
        score = np.percentile(sample, 60) if seen >= 6 else np.nan
        flagged = bool(np.isfinite(score) and score < limit)
        if flagged:
            low[ys, xs] = in_tile
        rows.append(
            {"window": [xs.start, ys.start, xs.stop, ys.stop], "pixels_with_detail": seen,
             "relative_sharpness": rounded(score), "likely_soft": flagged, "has_measurable_detail": seen >= 6}
        )
    return {
        "title": "Optical focus field",
        "annotation": vertices.tolist(),
        "statistics": {
            "supported_pixels": int(measured.sum()), "informative_pixels": int(informative.sum()),
            "soft_patches": sum(item["likely_soft"] for item in rows),
            "uniform_patches": sum(not item["has_measurable_detail"] for item in rows),
        },
        "windows": rows[:120],
        "legend": "A low-texture scene cannot provide a focus check, even if it looks soft.",
    }, {"main": output, "support": informative, "uncertain": low}


def _edge_pair_support(luminance, valid, axis, step):
    plus = np.roll(luminance, -step, axis=axis)
    minus = np.roll(luminance, step, axis=axis)
    a = np.roll(valid, step, axis=axis)
    b = np.roll(valid, -step, axis=axis)
    if axis == 0:
        a[:step] = False
        b[-step:] = False
    else:
        a[:, :step] = False
        b[:, -step:] = False
    paired = valid & a & b
    return paired, np.where(paired, plus - minus, np.nan)


def symmetry_check(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    light, valid = luminance_from_frame(frame)
    minimum = value_range(params.get("delta_light", .065), "Minimum clear boundary difference", .002, 1)
    spacing = integer(params.get("radius_px", 4), "Opposite reference distance", 1, 16)
    y_valid, y_gradient = _edge_pair_support(light, valid, 0, spacing)
    x_valid, x_gradient = _edge_pair_support(light, valid, 1, spacing)
    ready = y_valid & x_valid & selected
    failure = ready & (np.abs(y_gradient - x_gradient) > minimum)
    strength = np.where(ready, np.abs(y_gradient - x_gradient), np.nan)
    scale = frame.metadata.mm_per_pixel
    labelled, count = ndimage.label(failure)
    sections = summaries(labelled, strength, scale)
    return {
        "title": "Opposite-side contrast",
        "annotation": vertices.tolist(),
        "statistics": {
            "validated_pixels": int(ready.sum()), "asymmetric_pixels": int(failure.sum()),
            "asymmetric_mm2": rounded(area_mm2(failure.sum(), scale), 6),
            "contrasting_components": count, "spacing_mm": rounded(2 * spacing * scale),
        },
        "contrasts": sections,
        "legend": "Contrast comes from independent paired far-side measurements around each valid detector point.",
    }, {"main": strength, "support": ready, "uncertain": failure, "gradient_vertical": y_gradient, "gradient_horizontal": x_gradient}

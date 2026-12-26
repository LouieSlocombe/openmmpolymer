"""Observation-window stability for structural and dynamical measurements.

The rules are :mod:`openmmpolymer.convergence`'s, applied to a trajectory.
Every prefix uses the same coordinate sampling policy and histogram grids.
Stationary quantities are also measured in disjoint tail blocks. Prefixes
overlap, so their differences are stability diagnostics, never standard errors.
Unobserved diffusion, orientational relaxation and backbone decay remain
censored; extending a fit beyond the recorded trajectory cannot resolve them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np

from ._fitting import finite_or_none
from ._validation import require_in_range, require_integer, require_positive
from ._workflow import optional
from .conformation import (
    ConformationSeries,
    centre_of_mass_msd,
    chain_conformation,
    end_to_end_relaxation,
    persistence_length,
)
from .convergence import (
    DEFAULT_MIN_SAMPLES,
    DEFAULT_RELATIVE_TOLERANCE,
    DEFAULT_WINDOW_FRACTIONS,
    ENDPOINTS_REFUSAL,
    SNAPSHOT_REFUSAL,
    distinct_endpoints,
    require_fractions,
)
from .correlations import (
    MIN_WAVEVECTORS_PER_BIN,
    StructureFactor,
    _pair_limit,
    _reciprocal_floor,
    masked_argmax,
    peak_bins,
    radial_distribution,
    structure_factor,
)
from .structure import MAX_DISTRIBUTION_FRAMES, MAX_STRUCTURE_FACTOR_FRAMES
from .trajectory import (
    AnalysisError,
    Ensemble,
    backbone_indices,
    box_vectors_nm,
    capped_stride,
)


@dataclass(frozen=True)
class StructuralParameterConvergence:
    """Parameter stability, with unknown values and no manufactured error bar.

    Args:
        property_name: The measured parameter.
        value_unit: Its unit.
        values: Its value in each prefix, None where it was not measured or
            remained censored.
        valid: Whether each prefix's value is one to compare.
        block_values: Its value in each disjoint tail block, for a
            stationary parameter; empty for a dynamical one.
        relative_change: Spread of the last three prefix values over their
            scale, or None when one is missing.
        block_relative_change: The same over the blocks.
        resolved: Whether nothing refused it.
        notes: The standing caveat, then every refusal.
    """

    property_name: str
    value_unit: str
    values: tuple[float | None, ...]
    valid: tuple[bool, ...]
    block_values: tuple[float | None, ...]
    relative_change: float | None
    block_relative_change: float | None
    resolved: bool
    notes: tuple[str, ...]


@dataclass(frozen=True)
class StructuralWindow:
    """The measured scalars and full curves from one trajectory interval.

    Args:
        fraction: The share of the trajectory the interval covers.
        first_frame: Where it starts.
        n_frames: Frames in it.
        duration_ps: Time from its first frame to its last.
        values: Each parameter measured over it, None where there was none.
        valid: Whether each of those is a measurement rather than a
            censored or degenerate one.
        sample_counts: Frames or time origins behind each parameter.
        curves: The full curves the parameters were read off.
        configuration_varied: Whether anything moved except by translation.
        notes: What could not be measured over it.
    """

    fraction: float
    first_frame: int
    n_frames: int
    duration_ps: float
    values: dict[str, float | None]
    valid: dict[str, bool]
    sample_counts: dict[str, int]
    curves: dict[str, dict[str, tuple[float, ...]]]
    configuration_varied: bool
    notes: tuple[str, ...]


@dataclass(frozen=True)
class StructuralWindowConvergence:
    """All prefixes and disjoint blocks, including censored or sparse results.

    ``resolved`` requires every reported parameter to resolve. Read individual
    entries in ``parameters`` when only a subset is applicable to the system.
    This is observation-window stability, not proof of melt equilibration.

    Args:
        stage: The stage measured.
        windows: One interval per prefix fraction, each starting at frame 0.
        blocks: Three disjoint intervals spanning the final half, or fewer
            when it holds fewer than three frames.
        parameters: The stability of each parameter, by name.
        relative_tolerance: The most the compared values may spread.
        min_frames: Fewest frames a compared interval may rest on.
        settings: The strides, grids and masks every interval shared.
        resolved: Whether every parameter resolved.
        notes: The standing caveats.
    """

    stage: str
    windows: tuple[StructuralWindow, ...]
    blocks: tuple[StructuralWindow, ...]
    parameters: dict[str, StructuralParameterConvergence]
    relative_tolerance: float
    min_frames: int
    settings: dict[str, Any]
    resolved: bool
    notes: tuple[str, ...]


#: Every parameter measured, its unit, and whether it is stationary - a
#: property of the equilibrium state the tail blocks can check - rather than
#: dynamical, which only the prefixes can.
_PARAMETERS = {
    "persistence_length_nm": ("nm", True),
    "characteristic_ratio": ("dimensionless", True),
    "ratio_of_squares": ("dimensionless", True),
    "diffusion_coefficient_cm2_s": ("cm^2/s", False),
    "end_to_end_relaxation_time_ps": ("ps", False),
    "rdf_first_peak_nm": ("nm", True),
    "rdf_first_peak_height": ("dimensionless", True),
    "structure_factor_peak_per_nm": ("1/nm", True),
    "structure_factor_peak_height": ("dimensionless", True),
}


def _curve(**columns: Any) -> dict[str, tuple[float, ...]]:
    """A curve's columns as plain floats, for the report."""
    return {
        name: tuple(float(value) for value in values)
        for name, values in columns.items()
    }


def _configuration_varied(ensemble: Ensemble) -> bool:
    """Identical coordinates or translation alone supply no sampling evidence."""
    reference = None
    varied = False
    for frame in ensemble.frames():
        if not np.all(np.isfinite(frame.positions_nm)):
            raise AnalysisError(
                "Structural convergence needs finite recorded coordinates."
            )
        centred = frame.positions_nm - np.mean(frame.positions_nm, axis=0)
        if reference is None:
            reference = centred
        elif not np.allclose(centred, reference, rtol=1e-10, atol=1e-10):
            varied = True
    return varied


def _measure(
    ensemble: Ensemble,
    backbone: Sequence[int] | None,
    *,
    fraction: float,
    first_frame: int,
    stride: int,
    pair_stride: int,
    factor_stride: int,
    r_max_nm: float,
    rdf_bins: int,
    q_max_per_nm: float,
    q_bins: int,
    heavy_atoms_only: bool,
    max_lag_fraction: float,
    conformation: ConformationSeries | None = None,
) -> tuple[StructuralWindow, StructureFactor | None]:
    """Measure every parameter over one interval, noting what could not be.

    The structure factor's peak is left for the caller, which picks it from
    the bins every interval can resolve; the factor itself is returned for
    that. A *conformation* already measured over exactly this interval is
    used instead of measuring it again.
    """
    values: dict[str, float | None] = {name: None for name in _PARAMETERS}
    valid = {name: False for name in _PARAMETERS}
    counts = {name: 0 for name in _PARAMETERS}
    curves: dict[str, dict[str, tuple[float, ...]]] = {}
    notes: list[str] = []

    def record(name: str, value: float | None, count: int) -> None:
        """Keep a parameter's value, whether it counts, and what it was read from."""
        values[name], valid[name] = value, value is not None and value > 0
        counts[name] = count

    if backbone is not None:
        if conformation is None:
            conformation = optional(
                lambda: chain_conformation(ensemble, backbone, stride=stride),
                notes,
                "chain dimensions",
            )
        if conformation is not None:
            for name in ("characteristic_ratio", "ratio_of_squares"):
                record(
                    name,
                    finite_or_none(getattr(conformation.mean, name)),
                    conformation.n_frames,
                )
        persistence = optional(
            lambda: persistence_length(ensemble, backbone, stride=stride),
            notes,
            "persistence length",
        )
        if persistence is not None:
            record(
                "persistence_length_nm",
                finite_or_none(persistence.persistence_length_nm)
                if persistence.decayed
                else None,
                len(range(0, ensemble.n_frames, stride)),
            )
            curves["bond_correlation"] = _curve(
                separation_bonds=persistence.separation,
                correlation=persistence.correlation,
            )
            if not persistence.decayed:
                notes.append(
                    "Backbone correlation did not decay within the chain; "
                    "persistence length remains censored."
                )
        relaxation = optional(
            lambda: end_to_end_relaxation(
                ensemble, backbone, max_lag_fraction=max_lag_fraction
            ),
            notes,
            "end-to-end relaxation",
        )
        if relaxation is not None:
            record(
                "end_to_end_relaxation_time_ps",
                finite_or_none(relaxation.relaxation_time_ps)
                if relaxation.decorrelated
                else None,
                relaxation.n_origins,
            )
            curves["end_to_end_correlation"] = _curve(
                lag_ps=relaxation.lag_ps, correlation=relaxation.correlation
            )
            if not relaxation.decorrelated:
                notes.append(
                    "End-to-end correlation did not cross 1/e within observed lags; "
                    "relaxation time remains censored."
                )
    else:
        notes.append(
            "No backbone supplied; chain dimensions, persistence and orientational "
            "relaxation are unavailable."
        )
    displacement = optional(
        lambda: centre_of_mass_msd(
            ensemble, stride=stride, max_lag_fraction=max_lag_fraction
        ),
        notes,
        "COM diffusion",
    )
    if displacement is not None:
        record(
            "diffusion_coefficient_cm2_s",
            finite_or_none(displacement.diffusion_coefficient_cm2_s)
            if displacement.diffusive
            else None,
            displacement.n_origins,
        )
        curves["centre_of_mass_msd"] = _curve(
            lag_ps=displacement.lag_ps, msd_nm2=displacement.msd_nm2
        )
        if not displacement.diffusive:
            notes.append(
                f"COM MSD slope {displacement.log_slope:.3g} does not establish "
                "diffusion; coefficient remains censored."
            )
    distribution = optional(
        lambda: radial_distribution(
            ensemble,
            r_max_nm=r_max_nm,
            n_bins=rdf_bins,
            heavy_atoms_only=heavy_atoms_only,
            stride=pair_stride,
        ),
        notes,
        "RDF",
    )
    if distribution is not None:
        curves["radial_distribution"] = _curve(
            r_nm=distribution.r_nm,
            g_r=distribution.g_r,
            coordination_number=distribution.coordination_number,
        )
        for name, value in (
            ("rdf_first_peak_nm", distribution.first_peak_nm),
            ("rdf_first_peak_height", distribution.first_peak_height),
        ):
            finite = finite_or_none(value)
            values[name], valid[name] = (
                finite,
                finite is not None and finite > 0 and distribution.n_pairs > 0,
            )
            counts[name] = distribution.n_frames
    factor = optional(
        lambda: structure_factor(
            ensemble,
            q_max_per_nm=q_max_per_nm,
            n_bins=q_bins,
            heavy_atoms_only=heavy_atoms_only,
            stride=factor_stride,
        ),
        notes,
        "structure factor",
    )
    if factor is not None:
        curves["structure_factor"] = _curve(
            q_per_nm=factor.q_per_nm, s_q=factor.s_q, n_vectors=factor.n_vectors
        )
        for name in ("structure_factor_peak_per_nm", "structure_factor_peak_height"):
            counts[name] = factor.n_frames
    window = StructuralWindow(
        fraction=fraction,
        first_frame=first_frame,
        n_frames=ensemble.n_frames,
        duration_ps=max(0, ensemble.n_frames - 1) * ensemble.interval_ps,
        values=values,
        valid=valid,
        sample_counts=counts,
        curves=curves,
        configuration_varied=_configuration_varied(ensemble),
        notes=tuple(notes),
    )
    return window, factor


def _relative_change(values: Sequence[float | None]) -> float | None:
    """How far *values* spread over their scale, or None if one is missing."""
    if any(value is None for value in values) or not values:
        return None
    array = np.asarray(values, dtype=float)
    scale = max(abs(float(array[-1])), float(np.mean(np.abs(array))))
    # Dividing before ptp can cross the tolerance boundary by one ulp.
    return float(np.ptp(array) / scale) if scale > 0 else 0.0


def _parameter(
    name: str,
    unit: str,
    stationary: bool,
    windows: Sequence[StructuralWindow],
    blocks: Sequence[StructuralWindow],
    tolerance: float,
    minimum: int,
) -> StructuralParameterConvergence:
    """Judge one parameter over the prefixes and, if stationary, the blocks."""
    values = tuple(window.values[name] for window in windows)
    valid = tuple(window.valid[name] for window in windows)
    block_values = tuple(block.values[name] for block in blocks) if stationary else ()
    # Compare the final three prefixes, but retain earlier censored windows.
    selected = windows[-3:]
    change = _relative_change([window.values[name] for window in selected])
    block_change = _relative_change(block_values) if stationary else None
    refusals: list[str] = []
    if not distinct_endpoints([window.duration_ps for window in windows]):
        refusals.append(ENDPOINTS_REFUSAL)
    if not all(window.valid[name] for window in selected):
        refusals.append(
            "At least one of the last three windows is missing, censored or invalid."
        )
    if any(not window.configuration_varied for window in selected):
        refusals.append(
            "A compared prefix shows no configurational variation; repeated frozen "
            "coordinates cannot establish temporal convergence."
        )
    if any(window.sample_counts[name] < minimum for window in selected):
        refusals.append(
            f"Fewer than {minimum} sampled frames in a compared prefix; increase "
            "trajectory sampling or lift the frame cap."
        )
    if change is None or change > tolerance:
        refusals.append(
            "The last three prefix estimates do not agree within relative_tolerance."
        )
    if stationary:
        if len(blocks) < 3 or any(not block.valid[name] for block in blocks):
            refusals.append(
                "Three valid disjoint tail blocks are required for a stationary "
                "observable."
            )
        if any(block.sample_counts[name] < minimum for block in blocks):
            refusals.append(
                f"Disjoint tail blocks need at least {minimum} sampled frames each."
            )
        if any(not block.configuration_varied for block in blocks):
            refusals.append("A disjoint tail block shows no configurational variation.")
        if block_change is None or block_change > tolerance:
            refusals.append(
                "Disjoint tail estimates do not agree within relative_tolerance."
            )
    return StructuralParameterConvergence(
        property_name=name,
        value_unit=unit,
        values=values,
        valid=valid,
        block_values=block_values,
        relative_change=change,
        block_relative_change=block_change,
        resolved=not refusals,
        notes=(
            "Overlapping prefix differences are stability estimates, not standard "
            "errors.",
            *refusals,
        ),
    )


def structural_window_convergence(
    ensemble: Ensemble,
    backbone: Sequence[int] | None = None,
    *,
    window_fractions: Sequence[float] = DEFAULT_WINDOW_FRACTIONS,
    relative_tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
    min_frames: int = DEFAULT_MIN_SAMPLES,
    stride: int = 1,
    max_distribution_frames: int | None = MAX_DISTRIBUTION_FRAMES,
    max_structure_factor_frames: int | None = MAX_STRUCTURE_FACTOR_FRAMES,
    r_max_nm: float | None = None,
    rdf_bins: int = 150,
    q_max_per_nm: float = 40.0,
    q_bins: int = 100,
    heavy_atoms_only: bool = True,
    max_lag_fraction: float = 0.5,
    min_vectors_per_bin: int = MIN_WAVEVECTORS_PER_BIN,
    conformation: ConformationSeries | None = None,
) -> StructuralWindowConvergence:
    """Refit trajectory prefixes using fixed bins, lags policy and sampling.

    *conformation* is the chain-conformation series of the whole trajectory
    at this *stride*, when the caller has already measured it; the
    full-length prefix reuses it rather than measuring the trajectory twice.

    Pair/S(q) strides are chosen once from the entire trajectory. Their
    default caps match ordinary structural reports (50/8 frames), which
    against the default *min_frames* are too sparse ever to resolve: no S(q)
    window, and no g(r) tail block, can reach it. Set caps to ``None`` to use
    every ``stride``-th frame. The same RDF radius is legal for every
    observed box. S(q) peak comparisons use a common bin mask with adequate
    wavevectors per frame in every prefix and block. Missing modes stay
    missing.

    Stationary parameters also need agreement among three disjoint blocks
    spanning the final half of the trajectory. Dynamical parameters require
    their existing diffusion/decorrelation tests in each of the final three
    prefixes. These diagnostics do not measure statistical uncertainty or
    certify independently sampled configurations.

    Raises:
        ValueError: An option is out of range.
        TypeError: A count, stride or frame cap is not an integer.
        AnalysisError: *backbone* does not fit the chains, or the ensemble has
            no frames, no usable frame interval, nonfinite coordinates, a box
            edge that is not finite and positive, or a box the radius does not
            fit.
    """
    fractions = require_fractions(window_fractions)
    relative_tolerance = require_positive(relative_tolerance, name="relative_tolerance")
    min_frames = require_integer(min_frames, minimum=3, name="min_frames")
    stride = require_integer(stride, name="stride")
    require_integer(rdf_bins, name="rdf_bins")
    require_integer(q_bins, name="q_bins")
    require_integer(min_vectors_per_bin, name="min_vectors_per_bin")
    require_positive(q_max_per_nm, name="q_max_per_nm")
    require_in_range(
        max_lag_fraction,
        name="max_lag_fraction",
        minimum=0.0,
        maximum=0.5,
        include_minimum=False,
    )
    if ensemble.n_frames < 1:
        raise AnalysisError("The ensemble contains no frames.")
    if not ensemble.is_snapshot and (
        not math.isfinite(ensemble.interval_ps) or ensemble.interval_ps <= 0
    ):
        raise AnalysisError(
            "A trajectory needs a finite positive recorded frame interval."
        )
    path = (
        None
        if backbone is None
        else tuple(
            int(index) for index in backbone_indices(backbone, ensemble.atoms_per_chain)
        )
    )
    boxes = box_vectors_nm(ensemble)
    if not np.all(np.isfinite(boxes)) or np.any(np.linalg.det(boxes) <= 0):
        raise AnalysisError(
            "Structural convergence needs finite cell vectors and positive cell "
            "volumes."
        )
    options: dict[str, Any] = dict(
        stride=stride,
        pair_stride=capped_stride(ensemble.n_frames, stride, max_distribution_frames),
        factor_stride=capped_stride(
            ensemble.n_frames, stride, max_structure_factor_frames
        ),
        r_max_nm=_pair_limit(boxes, r_max_nm),
        rdf_bins=rdf_bins,
        q_max_per_nm=q_max_per_nm,
        q_bins=q_bins,
        heavy_atoms_only=heavy_atoms_only,
        max_lag_fraction=max_lag_fraction,
    )
    intervals: dict[
        tuple[int, int], tuple[StructuralWindow, StructureFactor | None]
    ] = {}

    def measure_interval(
        start: int, stop: int, fraction: float
    ) -> tuple[StructuralWindow, StructureFactor | None]:
        # Short trajectories can round several fractions to the same interval.
        key = (start, stop)
        if key not in intervals:
            intervals[key] = _measure(
                ensemble.window(start, stop),
                path,
                fraction=fraction,
                first_frame=start,
                conformation=(
                    conformation if start == 0 and stop == ensemble.n_frames else None
                ),
                **options,
            )
        window, factor = intervals[key]
        # Report windows own their mutable mappings even when measurements match.
        return replace(
            window,
            fraction=fraction,
            values=dict(window.values),
            valid=dict(window.valid),
            sample_counts=dict(window.sample_counts),
            curves={name: dict(columns) for name, columns in window.curves.items()},
        ), factor

    measured = [
        measure_interval(0, max(1, int(ensemble.n_frames * fraction)), fraction)
        for fraction in fractions
    ]
    boundaries = np.linspace(ensemble.n_frames // 2, ensemble.n_frames, 4, dtype=int)
    blocks = [
        measure_interval(
            int(start), int(stop), float((stop - start) / ensemble.n_frames)
        )
        for start, stop in pairwise(boundaries)
        if stop > start
    ]
    # A fixed, conservative q floor and eligibility mask avoid changing which
    # reciprocal bins can win the peak simply because a prefix is longer.
    all_measured = measured + blocks
    mask = np.ones(q_bins, dtype=bool)
    floor = max(_reciprocal_floor(box) for box in boxes)
    for _, factor in all_measured:
        if factor is None:
            mask[:] = False
        else:
            mask &= peak_bins(
                factor.q_per_nm,
                factor.n_vectors,
                factor.n_frames,
                floor,
                min_vectors_per_bin,
            )
    updated = []
    for measured_window, factor in all_measured:
        if factor is not None and mask.any():
            index = masked_argmax(factor.s_q, mask)
            values, valid = dict(measured_window.values), dict(measured_window.valid)
            for name, value in (
                ("structure_factor_peak_per_nm", factor.q_per_nm[index]),
                ("structure_factor_peak_height", factor.s_q[index]),
            ):
                values[name] = finite_or_none(float(value))
                valid[name] = values[name] is not None and float(value) > 0
            window = replace(measured_window, values=values, valid=valid)
        else:
            window = replace(
                measured_window,
                notes=(
                    *measured_window.notes,
                    "No common adequately populated S(q) peak bins across all windows.",
                ),
            )
        updated.append(window)
    prefix_windows = tuple(updated[: len(measured)])
    block_windows = tuple(updated[len(measured) :])
    parameters = {
        name: _parameter(
            name,
            unit,
            stationary,
            prefix_windows,
            block_windows,
            relative_tolerance,
            min_frames,
        )
        for name, (unit, stationary) in _PARAMETERS.items()
    }
    notes = [
        "Window stability is not a zero-rate correction, independent-replica "
        "uncertainty or proof of equilibration.",
        "Prefixes overlap; reported differences are not standard errors. All "
        "curves retain the same bin grids and global strides.",
        "End-to-end relaxation uses every recorded frame; other structural and COM "
        "analyses use the recorded stride settings.",
    ]
    if ensemble.is_snapshot:
        notes.append(SNAPSHOT_REFUSAL)
        parameters = {
            name: replace(
                parameter,
                resolved=False,
                notes=(*parameter.notes, SNAPSHOT_REFUSAL),
            )
            for name, parameter in parameters.items()
        }
    return StructuralWindowConvergence(
        stage=ensemble.stage,
        windows=prefix_windows,
        blocks=block_windows,
        parameters=parameters,
        relative_tolerance=relative_tolerance,
        min_frames=min_frames,
        settings={
            **options,
            "min_vectors_per_bin_per_frame": min_vectors_per_bin,
            "common_q_floor_per_nm": floor,
            "common_q_bins": tuple(bool(value) for value in mask),
        },
        resolved=all(item.resolved for item in parameters.values()),
        notes=tuple(notes),
    )

"""The machinery the measurement workflows share.

Every scan equilibrates once, records what it was asked for so that a resume
can be checked against it, and measures from the cell that equilibration
left - most of them by branching every replica and pass from it. The pieces of
that which are not specific to one measurement live here.

So do the conventions. A workflow that keeps one manifest runs every protocol
in it under its own name, so an interrupted run's manifest still says which
workflow it belongs to. Its stage names are numbered, so a run directory sorts
into run order, and free of dots, because a name becomes a file stem and
``Path.with_suffix`` would read a dot as an extension. And what it derives
goes in its own ``*_workflow.json`` beside the manifest rather than in it: the
manifest is the record of what ran, and a derived field in it would be stale
after the next resume.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, Self

import numpy as np
import numpy.typing as npt

from ._files import (
    ReportFiles,
    analysis_directory,
    file_sha256,
    write_json,
    write_report,
)
from ._fitting import PS_PER_NS
from ._validation import require_positive
from .protocols import (
    MANIFEST_NAME,
    Protocol,
    RunManifest,
    RunSummary,
    Stage,
    check_chain_options,
    reanchor,
    relocated,
    run_protocol,
    standard_melt_equilibration,
    validate_run_inputs,
)
from .reporters import TrajectoryOptions
from .trajectory import AnalysisError

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .simulate import RunContext

log = logging.getLogger(__name__)


def run_fingerprint(run: RunContext, *, spec_key: str = "system") -> dict[str, Any]:
    """The inputs a resumed scan has to share with the one that recorded it.

    *spec_key* names the System settings as each workflow's record already
    spells them, because those records are compared as saved.
    """
    return {
        spec_key: asdict(run.spec),
        "seed": run.seed,
        "system_sha256": hashlib.sha256(run.system_xml.encode()).hexdigest(),
        "coordinates_sha256": hashlib.sha256(
            np.asarray(run.box.positions_nm, dtype=np.float64).tobytes()
        ).hexdigest(),
        "box_nm": list(run.box.box_nm),
    }


def settled_state(
    summary: RunSummary, directory: Path, *, error: type[Exception], verb: str
) -> str:
    """The state the equilibration finished at, whether it ran or resumed.

    Taken from the summary, which threads the state through skipped stages as
    well as run ones, rather than from the last manifest entry with a state:
    on a resume that entry is whatever the previous attempt got furthest
    through, and every branch has to start from the *equilibrated* cell.
    """
    state = summary.final_state
    if state and Path(state).is_file():
        return str(state)
    raise error(
        f"{directory} has no finished equilibration stage to {verb} from. Run "
        "the equilibration first, or delete the manifest and start over."
    )


def equilibrated_box_nm(state_path: str | Path) -> list[float]:
    """The cell edges a saved state carries, in nanometres.

    Read from the state rather than from ``run.box``, which is the *packed*
    cell: strain measured against the packed edges would be measured against
    a cell that stopped existing at the first barostat move.
    """
    from ._state import box_diagonal_nm, read_state

    return [float(length) for length in box_diagonal_nm(read_state(state_path))]


def group_by_stem(names: Sequence[str]) -> list[tuple[str, ...]]:
    """Group stage names into one tuple of chunks per replica.

    Grouped on the stem a numeric chunk suffix hangs off, so a ladder split for
    resume comes back as one curve and two replicas do not come back as one. A
    name with no such suffix is a group of its own.
    """
    groups: dict[str, list[str]] = {}
    for name in names:
        stem, _, tail = name.rpartition("_")
        groups.setdefault(stem if stem and tail.isdigit() else name, []).append(name)
    return [tuple(group) for group in groups.values()]


def sample_spread(values: Sequence[float]) -> float | None:
    """The sample standard deviation of the finite values, or None below two.

    None rather than zero: one replica has no spread to report, and a zero
    would read as several runs that agreed perfectly.
    """
    usable = [value for value in values if math.isfinite(value)]
    if len(usable) < 2:
        return None
    return float(np.std(usable, ddof=1))


def validate_hold_times(
    values: Sequence[float], *, name: str = "hold_times_ps"
) -> tuple[float, ...]:
    """Require at least three distinct positive holds, in their requested order."""
    holds = tuple(require_positive(value, name=name) for value in values)
    if len(holds) < 3 or any(
        math.isclose(first, second, rel_tol=1e-8)
        for first, second in pairwise(sorted(holds))
    ):
        raise ValueError(f"{name} needs at least three distinct positive holds.")
    return holds


def require_positive_fields(
    spec: object, names: Iterable[str], *, optional: Iterable[str] = ()
) -> None:
    """Require each named field of *spec* to be a finite positive number.

    The *optional* ones may be None instead, which is how a spec says "skip
    this" or "no limit".
    """
    for name in names:
        require_positive(getattr(spec, name), name=name)
    for name in optional:
        value = getattr(spec, name)
        if value is not None:
            require_positive(value, name=name)


def equilibration_at(
    name: str, temperature_k: float, pressure_bar: float, **options: Any
) -> Protocol:
    """The standard melt equilibration, settled where a measurement is made."""
    base = standard_melt_equilibration(
        target_temperature_k=temperature_k, pressure_bar=pressure_bar, **options
    )
    return Protocol(name, base.stages)


def resume_chunks(n_items: int, item_ps: float, stage_ps: float) -> list[range]:
    """Split a ladder of *n_items* holds into stages of at most *stage_ps* each.

    The split is bookkeeping, not physics: each stage starts from the state
    the one before it left, so the history is continuous. What it buys is
    resume granularity - a stage is the unit a run picks itself back up at,
    and a hundred nanoseconds in one stage is a hundred nanoseconds to repeat.
    Every stage holds at least one item, however short *stage_ps* is.
    """
    size = max(1, int(stage_ps // item_ps))
    return [
        range(start, min(start + size, n_items)) for start in range(0, n_items, size)
    ]


@dataclass(frozen=True)
class StrainSchedule:
    """A compounded extension's increments, holds and nominal strain rate."""

    n_steps: int
    increment: float
    relax_ps: float

    @classmethod
    def reaching(cls, max_strain: float, increment: float, relax_ps: float) -> Self:
        """Reach a target with full increments, including any final overshoot."""
        steps = math.ceil(math.log1p(max_strain) / math.log1p(increment))
        return cls(max(1, steps), increment, relax_ps)

    def strain_after(self, n_steps: int) -> float:
        """Engineering strain after *n_steps* increments from the reference cell."""
        return float((1.0 + self.increment) ** n_steps - 1.0)

    @property
    def max_strain(self) -> float:
        """The strain reached by the last full increment."""
        return self.strain_after(self.n_steps)

    @property
    def total_ps(self) -> float:
        """Total duration of the holds."""
        return self.relax_ps * self.n_steps

    @property
    def strain_rate_per_ns(self) -> float:
        """Average engineering strain rate, in strain per nanosecond."""
        return self.max_strain / self.total_ps * PS_PER_NS


def deformation_stages(
    schedule: StrainSchedule,
    *,
    stem: str,
    chunk_digits: int,
    stage_ps: float,
    temperature_k: float,
    pressure_bar: float,
    axis: int,
    samples_per_step: int,
    timestep_fs: float,
    reference_box_nm: Sequence[float] | None = None,
    trajectory_ps: float | None = None,
) -> tuple[Stage, ...]:
    """Split one extension into chunks with continuous strain and velocities.

    The caller supplies its existing stage stem and suffix width: names seed
    the random streams and identify resumable output. Only the first chunk
    draws velocities. Given *reference_box_nm*, every chunk measures strain
    from that one cell; without it each takes the cell it starts in, which is
    right only for the first.
    """
    stages: list[Stage] = []
    for index, steps in enumerate(
        resume_chunks(schedule.n_steps, schedule.relax_ps, stage_ps)
    ):
        options: dict[str, Any] = {
            "temperature_k": temperature_k,
            "pressure_bar": pressure_bar,
            "axis": axis,
            "strain_increment": schedule.increment,
            "n_steps": len(steps),
            "relax_ps": schedule.relax_ps,
            "strain_start": schedule.strain_after(steps.start),
            "samples_per_step": samples_per_step,
            "timestep_fs": timestep_fs,
            "new_velocities": index == 0,
        }
        if reference_box_nm is not None:
            options["reference_box_nm"] = list(reference_box_nm)
        if trajectory_ps is not None:
            options["trajectory"] = TrajectoryOptions("xtc", trajectory_ps)
        stages.append(Stage(f"{stem}_{index:0{chunk_digits}d}", "deform", options))
    return tuple(stages)


def with_timestep(stages: Iterable[Stage], timestep_fs: float) -> tuple[Stage, ...]:
    """Pin every integrating stage to one timestep, retaining minimisation unchanged."""
    return tuple(
        stage
        if stage.kind == "minimise"
        else Stage(
            stage.name, stage.kind, {**stage.options, "timestep_fs": timestep_fs}
        )
        for stage in stages
    )


def with_reference_box(
    stages: Iterable[Stage], reference_box_nm: Sequence[float] | None
) -> tuple[Stage, ...]:
    """Tell every chunk of a strained branch the cell its strain is measured from.

    A state file carries the cell but not its origin, so a resumed chunk would
    otherwise open an already-strained cell and call that the unstrained one.
    """
    if reference_box_nm is None:
        return tuple(stages)
    origin = [float(value) for value in reference_box_nm]
    return tuple(
        Stage(stage.name, stage.kind, {**stage.options, "reference_box_nm": origin})
        for stage in stages
    )


def scan_listing(name: str, protocols: Iterable[Protocol]) -> Protocol:
    """Every stage a branched scan runs, as one protocol to price or inspect.

    Not one to run: run as a single protocol, the branches would follow each
    other instead of each starting from the equilibrated cell.
    """
    return Protocol(
        name, tuple(stage for protocol in protocols for stage in protocol.stages)
    )


def rate_request(fields: dict[str, Any]) -> dict[str, Any]:
    """Normalize a rate request with its strict, stringifying JSON policy.

    This is intentionally distinct from spec_request's permissive NaN policy
    and from the fail-closed protocol canonicalizer and report null encoding.
    """
    recorded: dict[str, Any] = json.loads(
        json.dumps(fields, allow_nan=False, default=str)
    )
    return recorded


def spec_request(
    spec: Any, *, drop: Iterable[str] = (), strict: bool = False, **extra: Any
) -> dict[str, Any]:
    """What a scan was asked for, in the form its workflow record stores it.

    Round-tripped through JSON before it is compared with anything, because a
    tuple comes back from a file as a list, and comparing the two directly
    would make every resume look like a change of settings. *drop* leaves out
    settings that do not change the dynamics, such as a budget. A *strict*
    request refuses a value JSON cannot encode; the others stringify it.
    """
    dropped = set(drop)
    settings = {key: value for key, value in asdict(spec).items() if key not in dropped}
    record = {"spec": settings, **extra}
    text = json.dumps(record) if strict else json.dumps(record, default=str)
    stored: dict[str, Any] = json.loads(text)
    return stored


def check_request(
    path: Path, request: dict[str, Any], *, error: type[Exception]
) -> dict[str, Any]:
    """The workflow record at *path*, refusing one made under another request.

    The manifest's provenance already refuses to resume a stage whose own
    options changed, but only once that stage is asked for again, and only for
    what a stage is told. A request is wider. It holds the settings the
    analysis reads, and the passes and replicas that a smaller request would
    simply not ask for again - leaving the old ones in the manifest for the
    analysis to find. So the whole request is compared here, before any
    dynamics, and the refusal names what changed.
    """
    if not path.is_file():
        return {}
    record: dict[str, Any] = json.loads(path.read_text())
    _check_request_record(path, record, request, error=error)
    return record


def _check_request_record(
    path: Path,
    record: dict[str, Any],
    request: dict[str, Any],
    *,
    error: type[Exception],
) -> None:
    """Compare an already-read workflow record with the requested settings."""
    previous = record.get("request")
    if previous is not None and previous != request:
        raise error(
            f"{path} records a scan run with different settings "
            f"({', '.join(_changed(previous, request)) or 'unknown'}), and "
            "resuming would keep results measured under the old ones. Settings or starting inputs changed. Run into "
            "a fresh directory, put the settings back, or rerun with resume=False."
        )


def require_scan_protocol(
    directory: Path,
    manifest: RunManifest | None,
    protocol: str,
    *,
    error: type[Exception],
) -> None:
    """Refuse a manifest belonging to another workflow."""
    if manifest is not None and manifest.protocol != protocol:
        raise error(
            f"{directory} contains a different protocol; use a fresh directory."
        )


def _refuse_unrecorded_runs(
    directory: Path, workflow: Path, *, error: type[Exception]
) -> NoReturn:
    """Refuse runs whose request was never recorded, so cannot be checked."""
    raise error(
        f"{directory} already holds runs without a request in {workflow.name}; "
        "the workflow record is missing or incomplete, so their settings cannot "
        "be verified. Use a fresh directory or rerun with resume=False."
    )


def check_scan_resume(
    run: RunContext,
    workflow: Path,
    request: dict[str, Any],
    protocol: str,
    *,
    resume: bool,
    error: type[Exception],
    read_record: Callable[[], dict[str, Any]] | None = None,
    precheck: Callable[[dict[str, Any], RunManifest | None], None] | None = None,
    require_record_for_empty_manifest: bool = True,
) -> dict[str, Any]:
    """Verify a single-manifest scan before changing files or starting dynamics.

    Domain checks run before input provenance, so damaged tensile prefixes keep
    their precise refusal. Most scans require a request even for an empty
    manifest; tensile historically allows that unstarted directory.
    """
    if not resume:
        return {}
    record = (
        check_request(workflow, request, error=error)
        if read_record is None
        else read_record()
    )
    directory = workflow.parent
    manifest = RunManifest.load(directory)
    require_scan_protocol(directory, manifest, protocol, error=error)
    if read_record is not None:
        _check_request_record(workflow, record, request, error=error)
    if precheck is not None:
        precheck(record, manifest)
    if (
        manifest is not None
        and (manifest.stages or require_record_for_empty_manifest)
        and record.get("request") is None
    ):
        _refuse_unrecorded_runs(directory, workflow, error=error)
    validate_run_inputs(run, directory)
    return record


def missing_state_names(stages: dict[str, dict[str, Any]]) -> Iterator[str]:
    """Completed stages whose recorded state files are unavailable."""
    for name, stage in stages.items():
        if not Path(stage.get("final_state", "")).is_file():
            yield name


def _changed(previous: Any, request: dict[str, Any]) -> list[str]:
    """The settings two requests disagree on, a spec's by field name."""
    if not isinstance(previous, dict):
        return ["request"]
    before, after = previous.get("spec", {}), request.get("spec", {})
    if isinstance(before, dict) and isinstance(after, dict):
        changed = {
            key
            for key in before.keys() | after.keys()
            if before.get(key) != after.get(key)
        }
    else:
        changed = {"spec"} if before != after else set()
    changed |= {
        key
        for key in (previous.keys() | request.keys()) - {"spec"}
        if previous.get(key) != request.get(key)
    }
    return sorted(changed)


def remaining_ps(stages: Iterable[Stage], manifest: RunManifest | None) -> float:
    """How much of *stages* the manifest does not already record as done."""
    done = set() if manifest is None else set(manifest.stages)
    return sum(stage.duration_ps for stage in stages if stage.name not in done)


def chain_options(
    chain_backbone: Sequence[int] | None,
    atoms_per_chain: int | None,
    expected_characteristic_ratio: float | None,
) -> dict[str, Any]:
    """The chain-measurement keywords a scan passes to every protocol it runs.

    A blend passes None for all three: its chains are not measured.
    """
    return {
        "chain_backbone": chain_backbone,
        "atoms_per_chain": atoms_per_chain,
        "expected_characteristic_ratio": expected_characteristic_ratio,
    }


def equilibrate(
    settle: Protocol,
    run: RunContext,
    directory: Path,
    *,
    resume: bool,
    error: type[Exception],
    verb: str,
    **chains: Any,
) -> tuple[str, list[float]]:
    """Run the equilibration a scan branches from; return its state and cell.

    *chains* goes to :func:`~openmmpolymer.protocols.run_protocol`, and
    *error* and *verb* to :func:`settled_state`.
    """
    summary = run_protocol(settle, run, directory, resume=resume, **chains)
    state = settled_state(summary, directory, error=error, verb=verb)
    box_nm = equilibrated_box_nm(state)
    log.info(
        "Equilibrated cell is %s nm; every branch starts from %s.",
        [round(value, 4) for value in box_nm],
        Path(state).name,
    )
    return state, box_nm


def run_branches(
    branches: Iterable[Protocol],
    run: RunContext,
    directory: Path,
    state_in: str,
    *,
    resume_first: bool = True,
    **chains: Any,
) -> None:
    """Run each branch from the equilibrated state, keeping what is recorded.

    A shared manifest already contains the equilibration, so branches normally
    resume. Rate scans use separate directories: on a forced rerun their first
    branch starts a fresh manifest, then later replicas keep earlier branches.
    """
    for index, protocol in enumerate(branches):
        run_protocol(
            protocol,
            run,
            directory,
            resume=resume_first or index > 0,
            state_in=state_in,
            **chains,
        )


def record_scan_request(
    workflow: Path,
    record: dict[str, Any],
    request: dict[str, Any],
    runs: Sequence[Path],
    *,
    resume: bool,
    **metadata: Any,
) -> None:
    """Save a checked request before dynamics, clearing runs it replaces.

    Call after request, input and budget checks. A forced rerun clears every
    participating manifest before saving its new request: interruption before
    any branch starts must not pair new settings with old completed replicas.
    Only the supplied manifests are removed; states and unrelated runs remain.
    """
    if not resume:
        for directory in runs:
            (directory / MANIFEST_NAME).unlink(missing_ok=True)
    workflow.parent.mkdir(parents=True, exist_ok=True)
    record.update(request=request, **metadata)
    write_json(workflow, record, strict=False)


def scan_request(
    run: RunContext, spec: Any, settle: Protocol, **chains: Any
) -> dict[str, Any]:
    """The measurement, preparation and starting inputs of a complete scan."""
    return spec_request(
        spec,
        equilibration=[asdict(stage) for stage in settle.stages],
        **run_fingerprint(run),
        **chains,
    )


def enforce_budget(
    total_ns: float,
    max_total_ns: float | None,
    *,
    error: type[Exception],
    message: Callable[[], str],
) -> None:
    """Refuse costs strictly over the budget; None leaves it unlimited."""
    if max_total_ns is not None and total_ns > max_total_ns:
        raise error(message())


@dataclass(frozen=True)
class MeasurementScan[R]:
    """A branched measurement: what names it, what it runs and what it reads.

    Args:
        protocol: The protocol name every stage of the scan runs under.
        workflow: The record written beside the manifest.
        error: What a refused scan raises.
        verb: What a branch does to the equilibrated cell, for messages.
        budget_advice: The scan-specific way out of an over-budget refusal.
        equilibration: Builds the settle from a spec and the equilibration
            keywords.
        branches: The protocols that start from the equilibrated cell, given
            the spec, a timestep and that cell - or None, for a listing.
        log_cost: Says what the scan costs, given the spec, the settle, the
            whole listing and how much of it is still to run.
        analyse: Reads the finished run directory under the spec.
        log_result: Says what was found.
    """

    protocol: str
    workflow: str
    error: type[Exception]
    verb: str
    budget_advice: str
    equilibration: Callable[..., Protocol]
    branches: Callable[[Any, float, Sequence[float] | None], list[Protocol]]
    log_cost: Callable[[Any, Protocol, Protocol, float], None]
    analyse: Callable[[Path, Any], R]
    log_result: Callable[[R, Any], None]


def run_measurement[R](
    scan: MeasurementScan[R],
    run: RunContext,
    run_dir: str | Path,
    spec: Any,
    *,
    resume: bool,
    chain_backbone: Sequence[int] | None,
    atoms_per_chain: int | None,
    expected_characteristic_ratio: float,
    **equilibration: Any,
) -> R:
    """Budget, record, equilibrate and branch a measurement, then read it back.

    Nothing is written before the budget and a resumed directory's settings
    have been checked. The request is saved before equilibration, and the
    reference cell before the measurement branches run.
    """
    from .simulate import safe_timestep_fs

    chains = checked_chain_options(
        run, chain_backbone, atoms_per_chain, expected_characteristic_ratio
    )
    directory = Path(run_dir)
    settle = scan.equilibration(spec, **equilibration)
    listing = scan_listing(scan.protocol, [settle, *scan.branches(spec, 2.0, None)])
    manifest = RunManifest.load(directory) if resume else None
    scan.log_cost(spec, settle, listing, remaining_ps(listing.stages, manifest))
    total_ns = listing.total_duration_ps / PS_PER_NS
    enforce_budget(
        total_ns,
        spec.max_total_ns,
        error=scan.error,
        message=lambda: (
            f"The scan is {total_ns:.1f} ns, over the {spec.max_total_ns:.1f} ns "
            f"budget. Shorten relax_ps, drop a replica, {scan.budget_advice}, or "
            "raise max_total_ns."
        ),
    )
    timestep_fs = safe_timestep_fs(spec.temperature_k, run.spec)
    run_branched_scan(
        run,
        directory / scan.workflow,
        scan_request(run, spec, settle, **chains),
        settle,
        lambda origin: scan.branches(spec, timestep_fs, origin),
        resume=resume,
        error=scan.error,
        verb=scan.verb,
        metadata={"timestep_fs": timestep_fs, "n_replicas": spec.n_replicas},
        **chains,
    )
    report = scan.analyse(directory, spec)
    scan.log_result(report, spec)
    return report


def run_branched_scan(
    run: RunContext,
    workflow: Path,
    request: dict[str, Any],
    settle: Protocol,
    branches: Callable[[Sequence[float]], Iterable[Protocol]],
    *,
    resume: bool,
    error: type[Exception],
    verb: str,
    metadata: dict[str, Any],
    read_record: Callable[[], dict[str, Any]] | None = None,
    precheck: Callable[[dict[str, Any], RunManifest | None], None] | None = None,
    require_record_for_empty_manifest: bool = True,
    **chains: Any,
) -> None:
    """Record, equilibrate and run a budgeted scan in one manifest.

    Check the complete request and starting inputs before writing anything.
    Save the request before equilibration and the reference cell before any
    branch, so interruptions during dynamics or analysis cannot leave stages
    without their settings. A forced rerun discards the old manifest before
    replacing its request; only equilibration resets it, and the branches
    preserve each other's results. The record is rebuilt on every run, so a
    resume carries nothing over from the previous record but what it checks.

    A custom reader retains a workflow's corrupt-record diagnostics, and
    *precheck* verifies domain-specific stage relationships before input checks.
    """
    directory = workflow.parent
    check_scan_resume(
        run,
        workflow,
        request,
        settle.name,
        resume=resume,
        error=error,
        read_record=read_record,
        precheck=precheck,
        require_record_for_empty_manifest=require_record_for_empty_manifest,
    )
    record: dict[str, Any] = {}
    record_scan_request(
        workflow, record, request, [directory], resume=resume, **metadata
    )
    start, origin = equilibrate(
        settle, run, directory, resume=resume, error=error, verb=verb, **chains
    )
    record.update(reference_box_nm=origin, start_state=start)
    write_json(workflow, record, strict=False)
    run_branches(branches(origin), run, directory, start, **chains)


def optional[T](read: Callable[[], T], notes: list[str], what: str) -> T | None:
    """Run a reader, turning "there is nothing to read" into a note.

    A measurement that was skipped and one that broke look the same from
    outside, and neither is a reason to fail the rest of a report: the note
    says which one is missing and why, and the report goes on without it.
    """
    try:
        return read()
    except AnalysisError as error:
        notes.append(f"{what}: {error}")
        return None


def write_report_files(
    run_dir: str,
    output_dir: str | Path | None,
    name: str,
    fields: dict[str, Any],
    figures: Iterable[tuple[str, Figure]],
    figure_format: str,
) -> ReportFiles:
    """Write a report's record and figures into ``<run_dir>/analysis``.

    Or into *output_dir*, for a run directory that should not be touched. The
    record opens with the version that wrote it and the versions that produced
    the run, so a surprising number can be placed. Each workflow owns its
    *fields* and computed properties; nested plain records can use ``asdict``
    when their fields are the recorded schema. An undefined diagnostic is
    written as null, as every report writes it. Each ``(stem, figure)`` pair is saved as
    ``<stem>.<figure_format>``, in the order *figures* yields them.
    """
    directory = analysis_directory(run_dir, output_dir)
    record = {**report_header(run_dir), **fields}
    return write_report(directory, name, record, figures, figure_format)


def report_header(
    run_dir: str | None, *, record_run_dir: bool = True
) -> dict[str, Any]:
    """What every report opens with: the version that wrote it, the run, the versions that produced it.

    *run_dir* None is a report with no run behind it, which records no
    versions; *record_run_dir* False keeps the versions but not the path, for
    a report that lists its runs some other way.
    """
    from . import __version__

    header: dict[str, Any] = {"openmmpolymer": __version__}
    if run_dir is not None and record_run_dir:
        header["run_dir"] = run_dir
    manifest = None if run_dir is None else RunManifest.load(run_dir)
    header["versions"] = {} if manifest is None else manifest.versions
    return header


# --------------------------------------------------------------------------
# Rate scans: one equilibration, every rate and replica branched from it
# --------------------------------------------------------------------------


def branch_runs(directory: Path, branches: Sequence[str]) -> list[Path]:
    """The run directories a rate scan writes: its equilibration, then each branch."""
    return [directory / "equilibration", *(directory / name for name in branches)]


def recorded_run_dirs(workflow: Path, record: dict[str, Any]) -> list[str]:
    """The rate directories the *record* read from *workflow* names, by name."""
    names = record.get("run_dirs")
    if not isinstance(names, list) or not names:
        raise AnalysisError(f"{workflow} records no rate run directories.")
    return names


def resumable_record(
    run: RunContext,
    workflow: Path,
    request: dict[str, Any],
    branches: Sequence[str],
    *,
    resume: bool,
    error: type[Exception],
    fingerprinted: bool = True,
) -> dict[str, Any]:
    """The saved record a branched scan goes on from, once it is safe to.

    A forced rerun returns an empty record without checking the previous run;
    :func:`record_scan_request` then clears its manifests before saving it.
    On a resume, the manifests say what each run did, not that the runs belong
    together, so this refuses before anything is written: a record of another
    request; runs in the directory that no record accounts for;
    completed stages whose saved states are gone, *branches* whose common
    starting state is missing, changed or was never fingerprinted, or a
    *run* other than the one the equilibration recorded. Resuming any of them
    would mix branches that did not all start from one verified cell.
    *fingerprinted* False admits a record that predates the fingerprint: each
    branch stage's own provenance still ties it to the state it started from.

    Returns the record to extend: empty, unless resuming.
    """
    if not resume:
        return {}
    directory = workflow.parent
    record = check_request(workflow, request, error=error)
    if (
        record.get("request") is None
        and directory.is_dir()
        and any(directory.rglob(MANIFEST_NAME))
    ):
        _refuse_unrecorded_runs(directory, workflow, error=error)
    runs = branch_runs(directory, branches)
    for path in runs:
        manifest = path / MANIFEST_NAME
        if not manifest.is_file():
            continue
        stages = json.loads(manifest.read_text()).get("stages", {})
        for stage in stages.values():
            reanchor(stage, path)
        if next(missing_state_names(stages), None) is not None:
            raise error(
                f"{path} has completed stages with missing states; restore them "
                "or rerun with resume=False."
            )
    fingerprint = record.get("start_state_sha256")
    if fingerprint is not None:
        start = Path(relocated(record.get("start_state", ""), runs[0]))
        if not start.is_file() or file_sha256(start) != fingerprint:
            raise error(
                "The common preparation state is missing or no longer matches its "
                "recorded fingerprint; restore it or rerun with resume=False."
            )
    elif fingerprinted and any((path / MANIFEST_NAME).is_file() for path in runs[1:]):
        raise error(
            "Existing rate branches have no preparation-state fingerprint; rerun "
            "with resume=False so every branch starts from one verified state."
        )
    validate_run_inputs(run, runs[0])
    return record


def start_fingerprint(
    state: str, record: dict[str, Any], *, error: type[Exception]
) -> str:
    """The digest of the state every branch starts from, refusing a changed one.

    An equilibration that had to run again on a resume would otherwise hand
    the branches still to come a different cell from the ones measured.
    """
    digest = file_sha256(state)
    if record.get("start_state_sha256", digest) != digest:
        raise error(
            "The common preparation state changed; restore it or rerun with "
            "resume=False."
        )
    return digest


def record_start(
    workflow: Path,
    record: dict[str, Any],
    start: str,
    *,
    error: type[Exception],
    **extra: Any,
) -> None:
    """Save the state every branch starts from, fingerprinted, and *extra* beside it.

    The fingerprint refuses a start that changed since the record was written.
    """
    record.update(
        start_state=start,
        start_state_sha256=start_fingerprint(start, record, error=error),
        **extra,
    )
    write_json(workflow, record)


def strain_ladder(
    strain_start: float, strain_increment: float, n_steps: int
) -> npt.NDArray[np.float64]:
    """The strains a deformation stage records, compounding from *strain_start*.

    Each increment scales a cell the one before it already scaled, so step
    *i* of the stage ends at ``(1 + start) (1 + increment)**i - 1``.
    """
    steps = np.arange(1, n_steps + 1)
    return np.asarray(
        (1.0 + strain_start) * (1.0 + strain_increment) ** steps - 1.0,
        dtype=np.float64,
    )


def require_samples(
    samples: Mapping[str, Any],
    key: str,
    expected: Any,
    *,
    message: str,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
) -> npt.NDArray[np.float64]:
    """The recorded ``samples[key]``, refusing one missing, short or different.

    A resumed or hand-edited run can carry a stage whose samples no longer
    match what the workflow asked for; the shape and the values are compared
    together, and *message* names what differed.
    """
    recorded = np.asarray(samples.get(key, []), dtype=float)
    wanted = np.asarray(expected, dtype=float)
    if recorded.shape != wanted.shape or not np.allclose(
        recorded, wanted, rtol=rtol, atol=atol
    ):
        raise AnalysisError(message)
    return recorded


def checked_chain_options(
    run: RunContext,
    chain_backbone: Sequence[int] | None,
    atoms_per_chain: int | None,
    expected_characteristic_ratio: float | None,
) -> dict[str, Any]:
    """The chain-measurement keywords, checked against the cell they describe."""
    check_chain_options(run, chain_backbone, atoms_per_chain)
    return chain_options(chain_backbone, atoms_per_chain, expected_characteristic_ratio)


def require_distinct(directories: Sequence[Path], *, what: str) -> None:
    """Refuse an empty series, or one that names a run directory twice.

    Named twice - directly, or once directly and once through its scan's
    record - a run's replicas would count twice, as if independent.
    """
    if not directories:
        raise AnalysisError(f"Supply run directories containing {what}.")
    seen: set[Path] = set()
    for directory in directories:
        if directory in seen:
            raise AnalysisError(f"{directory} was supplied more than once.")
        seen.add(directory)

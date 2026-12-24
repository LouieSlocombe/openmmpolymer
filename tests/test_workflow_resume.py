"""Scan request validation, interruption, resume and replacement."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from openmmpolymer import _workflow, mechanical, protocols, tensile, viscoelastic
from openmmpolymer._files import file_sha256
from openmmpolymer._workflow import record_scan_request, resumable_record
from openmmpolymer.protocols import (
    Protocol,
    ProtocolError,
    RunManifest,
    RunSummary,
    Stage,
    run_protocol,
)
from openmmpolymer.simulate import RunContext

from .helpers import QUICK_EQUILIBRATION, snapshot_files


@dataclass(frozen=True)
class Scan:
    run: Callable[..., Any]
    spec: mechanical.ModulusSpec | viscoelastic.RelaxationSpec | tensile.TensileSpec
    record_name: str
    measurement_stem: str
    error: type[Exception]


@pytest.fixture(params=("mechanical", "relaxation", "breaking", "elongation", "yield"))
def scan(request: pytest.FixtureRequest) -> Scan:
    if request.param in ("breaking", "elongation", "yield"):
        name = request.param
        measurements: dict[
            str, tuple[tensile.TensileMeasurement[Any], Callable[..., Any]]
        ] = {
            "breaking": (tensile.BREAKING, tensile.run_breaking_scan),
            "elongation": (tensile.ELONGATION, tensile.run_elongation_scan),
            "yield": (tensile.YIELD, tensile.run_yield_scan),
        }
        measurement, run_scan = measurements[name]
        options: dict[str, Any] = (
            {"max_strain": 0.024, "stage_ps": 0.2, "fit_max_strain": 0.0125}
            if name == "yield"
            else {"max_strain": 0.012, "stage_ps": 0.1}
        )
        return Scan(
            run_scan,
            measurement.spec(
                temperature_k=120.0,
                relax_ps=0.05,
                n_replicas=2,
                samples_per_step=2,
                strain_increment=0.002,
                **options,
            ),
            measurement.workflow_name,
            f"06_{name}",
            measurement.error,
        )
    if request.param == "mechanical":
        return Scan(
            mechanical.run_modulus_scan,
            mechanical.ModulusSpec(
                temperature_k=120.0,
                strain_increment=0.004,
                max_strain=0.012,
                relax_ps=0.3,
                elastic_strain_limit=0.012,
                n_replicas=2,
                samples_per_step=4,
                stage_ps=1.0,
                load_stresses_bar=None,
                bulk_pressures_bar=None,
                shear_strains=None,
            ),
            mechanical.WORKFLOW_NAME,
            mechanical.DEFORM_STEM,
            mechanical.MechanicalError,
        )
    return Scan(
        viscoelastic.run_relaxation_scan,
        viscoelastic.RelaxationSpec(
            temperature_k=120.0,
            step_strain=0.04,
            baseline_ps=0.5,
            relax_ps=3.0,
            stage_ps=3.0,
            n_replicas=2,
            sample_every_ps=0.05,
            late_sample_every_ps=0.2,
            late_after_ps=1.0,
            bins_per_decade=8,
        ),
        viscoelastic.WORKFLOW_NAME,
        viscoelastic.RELAX_STEM,
        viscoelastic.ViscoelasticError,
    )


class Interrupted(RuntimeError):
    """Stop at a known point in a scan without losing its saved artifacts."""


@pytest.mark.parametrize("stage_name", ["missing", ""])
def test_rate_missing_state_refusal_keeps_short_circuiting(
    tmp_path: Path, argon_run: Any, stage_name: str
) -> None:
    workflow = tmp_path / "rate_workflow.json"
    workflow.write_text(json.dumps({"request": {}}))
    preparation = tmp_path / "equilibration"
    preparation.mkdir()
    (preparation / "manifest.json").write_text(
        json.dumps(
            {
                "stages": {
                    stage_name: {"final_state": str(tmp_path / "missing.xml")},
                    "malformed": {"final_state": None},
                }
            }
        )
    )
    before = snapshot_files(tmp_path, mtimes=True)
    with pytest.raises(ValueError, match="completed stages with missing states"):
        resumable_record(argon_run, workflow, {}, [], resume=True, error=ValueError)
    assert snapshot_files(tmp_path, mtimes=True) == before


def test_a_moved_rate_scan_is_resumed_from_where_it_is(
    tmp_path: Path, argon_run: Any
) -> None:
    """The branches' states and their common start are recorded as paths into
    the directory the scan ran in, which is not where it is any more."""
    preparation = tmp_path / "moved/equilibration"
    preparation.mkdir(parents=True)
    start = preparation / "05.state.xml"
    start.write_text("equilibrated state")
    then = "gone/equilibration/05.state.xml"
    protocol = Protocol("scan", (Stage("05", "minimise"),))
    manifest = protocols._prepare_manifest(
        protocol, argon_run, preparation, resume=False, state_in=None
    )
    manifest.stages["05"] = {"final_state": then}
    manifest.save(preparation)
    record = {
        "request": {"spec": {}},
        "start_state": then,
        "start_state_sha256": file_sha256(start),
    }
    workflow = tmp_path / "moved/rate_workflow.json"
    workflow.write_text(json.dumps(record))
    resumed = resumable_record(
        argon_run, workflow, {"spec": {}}, [], resume=True, error=ValueError
    )
    assert resumed == record


@pytest.mark.parametrize(
    ("damage", "message", "error"),
    [
        ("request", "different settings", ValueError),
        ("orphan", "settings cannot be verified", ValueError),
        ("missing_request", "settings cannot be verified", ValueError),
        ("stage_state", "completed stages with missing states", ValueError),
        ("start_state", "recorded fingerprint", ValueError),
        ("fingerprint", "no preparation-state fingerprint", ValueError),
        ("run_inputs", "starting inputs changed", ProtocolError),
    ],
)
def test_forced_rerun_ignores_records_that_cannot_be_resumed(
    tmp_path: Path,
    argon_run: Any,
    damage: str,
    message: str,
    error: type[Exception],
) -> None:
    workflow = tmp_path / "rate_workflow.json"
    request = {"spec": {"n_replicas": 1}}
    start = tmp_path / "start.xml"
    start.write_text("original equilibrated state")
    record: dict[str, Any] = {
        "request": request,
        "start_state": str(start),
        "start_state_sha256": file_sha256(start),
    }
    branch = tmp_path / "rate_00"
    branch.mkdir()
    manifest = RunManifest(protocol="scan", seed=argon_run.seed)
    if damage == "request":
        record["request"] = {"spec": {"n_replicas": 2}}
    elif damage == "missing_request":
        del record["request"]
    elif damage == "stage_state":
        manifest.stages = {"finished": {"final_state": str(tmp_path / "gone.xml")}}
    elif damage == "start_state":
        start.unlink()
    elif damage == "fingerprint":
        del record["start_state_sha256"]
    elif damage == "run_inputs":
        preparation = tmp_path / "equilibration"
        preparation.mkdir()
        RunManifest(
            protocol="scan",
            seed=argon_run.seed,
            provenance={"version": 1, "run": {}},
        ).save(preparation)
    manifest.save(branch)
    if damage != "orphan":
        workflow.write_text(json.dumps(record))
    before = snapshot_files(tmp_path, mtimes=True)

    with pytest.raises(error, match=message):
        resumable_record(
            argon_run, workflow, request, ["rate_00"], resume=True, error=ValueError
        )
    assert (
        resumable_record(
            argon_run, workflow, request, ["rate_00"], resume=False, error=ValueError
        )
        == {}
    )
    assert snapshot_files(tmp_path, mtimes=True) == before


@pytest.mark.parametrize("resume", [False, True])
def test_recording_request_resets_only_participating_manifests_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    workflow = tmp_path / "rate_workflow.json"
    workflow.write_text("previous request")
    runs = [tmp_path / "equilibration", tmp_path / "rate_00", tmp_path / "rate_01"]
    unrelated = tmp_path / "unrelated"
    for directory in [*runs, unrelated]:
        directory.mkdir()
        (directory / "manifest.json").write_text("previous manifest")
        (directory / "state.xml").write_text("saved state")
    request = {"spec": {"n_replicas": 1}}
    record: dict[str, Any] = {}

    def interrupted_write(path: Path, contents: Any, *, strict: bool) -> str:
        assert path == workflow
        assert contents == {"request": request, "run_dirs": ["rate_00", "rate_01"]}
        assert strict is False
        assert all(
            (directory / "manifest.json").exists() == resume for directory in runs
        )
        assert (unrelated / "manifest.json").read_text() == "previous manifest"
        assert all(
            (directory / "state.xml").read_text() == "saved state" for directory in runs
        )
        raise RuntimeError("interrupted request write")

    monkeypatch.setattr(_workflow, "write_json", interrupted_write)
    with pytest.raises(RuntimeError, match="interrupted request write"):
        record_scan_request(
            workflow,
            record,
            request,
            runs,
            resume=resume,
            run_dirs=["rate_00", "rate_01"],
        )
    assert workflow.read_text() == "previous request"


def test_request_is_saved_before_the_first_dynamics(
    scan: Scan, argon_run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def interrupt(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        saved = json.loads((Path("run") / scan.record_name).read_text())
        assert saved["request"]["spec"]["n_replicas"] == 2
        assert saved["request"]["seed"] == argon_run.seed
        assert saved["request"]["equilibration"]
        raise Interrupted("before equilibration")

    monkeypatch.setattr(_workflow, "run_protocol", interrupt)
    with pytest.raises(Interrupted, match="before equilibration"):
        scan.run(argon_run, "run", spec=scan.spec, **QUICK_EQUILIBRATION)
    assert calls == 1


@pytest.mark.parametrize(
    "change",
    (
        "replicas",
        "equilibration",
        "seed",
        "system",
        "coordinates",
        "settings",
        "chains",
    ),
)
def test_interrupted_request_refuses_changed_inputs_without_writing(
    scan: Scan, argon_run: Any, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    calls = 0

    def interrupt(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        raise Interrupted("before equilibration")

    monkeypatch.setattr(_workflow, "run_protocol", interrupt)
    with pytest.raises(Interrupted):
        scan.run(argon_run, "run", spec=scan.spec, **QUICK_EQUILIBRATION)
    before = snapshot_files(Path("run"), mtimes=True)

    run, spec = argon_run, scan.spec
    options = dict(QUICK_EQUILIBRATION)
    if change == "replicas":
        spec = replace(spec, n_replicas=1)
    elif change == "equilibration":
        options["nvt_ps"] *= 2
    elif change == "seed":
        run = replace(run, seed=run.seed + 1)
    elif change == "system":
        run = replace(run, system_xml=run.system_xml + "\n")
    elif change == "coordinates":
        positions = run.box.positions_nm.copy()
        positions[0, 0] += 0.01
        run = replace(run, box=replace(run.box, positions_nm=positions))
    elif change == "settings":
        run = replace(run, spec=replace(run.spec, hydrogen_mass_amu=3.0))
    else:
        options["expected_characteristic_ratio"] = 8.0

    if change == "chains" and isinstance(scan.spec, tensile.TensileSpec):
        # These options have never been part of a tensile workflow request.
        with pytest.raises(Interrupted):
            scan.run(run, "run", spec=spec, **options)
        assert calls == 2
        saved = json.loads((Path("run") / scan.record_name).read_text())
        assert "expected_characteristic_ratio" not in saved["request"]
        return
    with pytest.raises(scan.error, match="different settings"):
        scan.run(run, "run", spec=spec, **options)
    assert calls == 1
    assert snapshot_files(Path("run"), mtimes=True) == before


@pytest.mark.parametrize(
    ("existing", "message"),
    (
        ("orphan-manifest", "without a request"),
        ("missing-request", "without a request"),
        ("foreign-protocol", "different protocol"),
        ("legacy-request", "different settings"),
    ),
)
def test_unverifiable_runs_require_an_explicit_fresh_start(
    scan: Scan,
    argon_run: Any,
    monkeypatch: pytest.MonkeyPatch,
    existing: str,
    message: str,
) -> None:
    directory = Path("run")
    workflow = directory / scan.record_name
    protocols: list[str] = []

    def interrupt(protocol: Protocol, *args: Any, **kwargs: Any) -> None:
        protocols.append(protocol.name)
        assert not (directory / "manifest.json").exists()
        saved = json.loads(workflow.read_text())
        assert saved["request"]["spec"]["n_replicas"] == 2
        assert saved["request"]["seed"] == argon_run.seed
        assert saved["request"]["equilibration"]
        raise Interrupted("before equilibration")

    monkeypatch.setattr(_workflow, "run_protocol", interrupt)
    with pytest.raises(Interrupted):
        scan.run(argon_run, directory, spec=scan.spec, **QUICK_EQUILIBRATION)

    record = json.loads(workflow.read_text())
    if existing == "orphan-manifest":
        workflow.unlink()
    elif existing == "missing-request":
        del record["request"]
        workflow.write_text(json.dumps(record))
    elif existing == "legacy-request":
        record["request"] = {"spec": record["request"]["spec"]}
        workflow.write_text(json.dumps(record))
    RunManifest(
        protocol="other_scan" if existing == "foreign-protocol" else protocols[0],
        seed=argon_run.seed,
        stages={"unverified_measurement": {"samples": {}}},
    ).save(directory)
    before = snapshot_files(directory, mtimes=True)

    if isinstance(scan.spec, tensile.TensileSpec):
        if existing == "orphan-manifest":
            message = "workflow record"
        elif existing == "missing-request":
            message = "different settings"
    with pytest.raises(scan.error, match=message):
        scan.run(argon_run, directory, spec=scan.spec, **QUICK_EQUILIBRATION)
    assert len(protocols) == 1
    assert snapshot_files(directory, mtimes=True) == before

    with pytest.raises(Interrupted):
        scan.run(
            argon_run,
            directory,
            spec=scan.spec,
            resume=False,
            **QUICK_EQUILIBRATION,
        )
    assert len(protocols) == 2


@pytest.mark.usefixtures("short_pushoff")
def test_interrupted_replicas_resume_consistently_and_force_rerun_replaces_them(
    scan: Scan, argon_scan_run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the two-to-one replica bug against real CPU state files.

    The interruption comes after both replicas wrote their measurements but
    before the scan can analyse them. An unchanged resume must retain two;
    only an explicit rerun may replace them with one.
    """
    interrupted = False

    def interrupt_after_second_replica(
        protocol: Protocol, run: RunContext, directory: Path, **options: Any
    ) -> RunSummary:
        nonlocal interrupted
        if protocol.stages[0].name.startswith(scan.measurement_stem):
            saved = json.loads((directory / scan.record_name).read_text())
            assert saved["start_state"] == options["state_in"]
            assert saved["reference_box_nm"] == pytest.approx(
                protocol.stages[0].options["reference_box_nm"]
            )
        summary = run_protocol(protocol, run, directory, **options)
        if not interrupted and any(
            stage.name.startswith(f"{scan.measurement_stem}_r1_")
            for stage in protocol.stages
        ):
            interrupted = True
            raise Interrupted("after two replicas")
        return summary

    monkeypatch.setattr(_workflow, "run_protocol", interrupt_after_second_replica)
    with pytest.raises(Interrupted, match="after two replicas"):
        scan.run(argon_scan_run, "run", spec=scan.spec, **QUICK_EQUILIBRATION)

    directory = Path("run")
    before = snapshot_files(directory, mtimes=True)
    one_replica = replace(scan.spec, n_replicas=1)
    with pytest.raises(scan.error, match="different settings"):
        scan.run(argon_scan_run, directory, spec=one_replica, **QUICK_EQUILIBRATION)
    assert snapshot_files(directory, mtimes=True) == before

    manifest_before = (directory / "manifest.json").read_bytes()
    resumed = scan.run(argon_scan_run, directory, spec=scan.spec, **QUICK_EQUILIBRATION)
    assert len(resumed.curves) == 2
    assert (directory / "manifest.json").read_bytes() == manifest_before

    def interrupt_before_replacement(*args: Any, **kwargs: Any) -> None:
        saved = json.loads((directory / scan.record_name).read_text())
        assert saved["request"]["spec"]["n_replicas"] == 1
        if (directory / "manifest.json").is_file():
            manifest = json.loads((directory / "manifest.json").read_text())
            assert not any(
                name.startswith(scan.measurement_stem) for name in manifest["stages"]
            )
        raise Interrupted("before replacement equilibration")

    monkeypatch.setattr(_workflow, "run_protocol", interrupt_before_replacement)
    with pytest.raises(Interrupted, match="before replacement equilibration"):
        scan.run(
            argon_scan_run,
            directory,
            spec=one_replica,
            resume=False,
            **QUICK_EQUILIBRATION,
        )

    monkeypatch.setattr(_workflow, "run_protocol", run_protocol)
    replaced = scan.run(
        argon_scan_run, directory, spec=one_replica, **QUICK_EQUILIBRATION
    )
    assert len(replaced.curves) == 1
    saved = json.loads((directory / scan.record_name).read_text())
    replica_count = (
        len(saved["replica_stages"])
        if isinstance(scan.spec, tensile.TensileSpec)
        else saved["n_replicas"]
    )
    assert replica_count == saved["request"]["spec"]["n_replicas"] == 1
    manifest = json.loads((directory / "manifest.json").read_text())
    assert not any(
        name.startswith(f"{scan.measurement_stem}_r1_") for name in manifest["stages"]
    )

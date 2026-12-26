# User guide

[Installation and quickstart](../README.md) · [First-principles tutorial](first_principles.md) ·
[Step-by-step property examples](main_properties.md) ·
[Reference benchmark](../benchmarks/README.md)

The examples below continue from the `chain` and `run` built in the
[quickstart](../README.md#a-polyethylene-melt).

## The constraints everything follows from

**One molecule, one residue.** forcefill will not parameterise a residue
bonded to its neighbours, and it is right not to: a stand-alone GAFF treatment
of a chain-linked residue is not valid. So a chain is built, charged and
parameterised whole.

**Charges are assigned here, not by the backend.** AM1-BCC runs a
semi-empirical QM calculation that stops being tractable at a few hundred
atoms - a twenty-unit polyethylene chain is already there - so the default is a
graph neural network that scales with the number of atoms. openmmforcefields
uses charges a molecule already carries instead of running AM1-BCC.

| Method | Practical chain size | Notes |
|---|---|---|
| `nagl` | thousands of atoms | The default. AM1-BCC quality. |
| `am1bcc` | a few hundred atoms | The reference; `sqm` is the wall. |
| `gasteiger` | unbounded | Qualitative: fine for a polyolefin, several per cent out for an ester or an amide. |

**One conformer per chain, grown rather than embedded.** packmol places each
structure as a rigid body, so packing one conformer forty times gives forty
identical coils: build `n_conformers=n_chains`. RDKit's ETKDG collapses a long
chain into a globule, so chains of four units or more are grown unit by unit
from torsions drawn to match the characteristic ratio, with a self-avoidance
check, and `build_chain` says when the result drifts from it.

**Equilibration is reported, not claimed.** packmol places chains that do not
interpenetrate, and the Rouse time of a melt is tens of nanoseconds - longer
than the high-temperature stages here. The manifest records `<R²>`, the radius
of gyration and the measured characteristic ratio against the expected one.
`melt_equilibration` gives a verdict: the volume must have stopped drifting
faster than its own noise *and* the chains' centres of mass must have moved
further than the chains are big, diffusively. It needs a trajectory from the
equilibration (`npt_trajectory` on the protocol, `npt_trajectory_ps` on a
`TgSpec`, `--check-melt` on the command line); without one the verdict is
False and `unchecked` says which half was missing.

**The backbone is recorded with the run.** The backbone indices come from the
attachment points the caps consumed, and nothing downstream can recover them
from the structure alone. A protocol given `chain_backbone` records it in the
manifest; analysis uses a backbone you give it, then the recorded one, and
otherwise infers the longest shortest path through one chain's heavy atoms and
says so in `backbone_source`.

## Blends

`build_blend` and `openmmpolymer --blend` build a cell of several polymers.
- Each polymer is built, charged and parameterised on its own, exactly as for a
  melt, and cached on its own.
- The force fields are then merged.
- The chains are packed together, one polymer after another, so each polymer's
  chains form one contiguous block of the topology.
- A rebuild is checked against the record of the first build, as for a melt.

The blend file gives each polymer a `[[species]]` table:

```toml
[[species]]
monomer = "[*]CC[*]"
degree_of_polymerization = 30
chains = 32
residue_name = "PE"

[[species]]
monomer = "[*]CC([*])c1ccccc1"
degree_of_polymerization = 20
chains = 16
residue_name = "PS"
characteristic_ratio = 9.5
```

```bash
openmmpolymer --blend pe_ps.toml --target-density 0.95 -t 450 -o blend
```

- **Required keys:** `monomer`, `chains` and `residue_name`.
- **Optional keys:** `degree_of_polymerization`, `head_cap`, `tail_cap`,
  `tacticity` and `characteristic_ratio`.
- **Flags that conflict with `--blend`:** the flags that describe a single
  chain (`-n`, `-c`, `-r`, the caps, `--tacticity` and
  `--characteristic-ratio`). Set these per polymer in the file instead.
- **Flags that apply to the whole cell:** `--seed`, the densities,
  `--charge-method` and `--conformers`.
- **What the request records:** every polymer's settings, not the file name. A
  rerun with an edited file is therefore a different request.

**Every polymer needs its own residue name.** The residue name names the
polymer's files (`PE_0.sdf`, `PE_ff.xml`), its force-field template and its
chains in the topology. Two names that differ only in case would overwrite
each other's files on some filesystems, so they are refused too.

**Blends use the smirnoff backend only.** SMIRNOFF atom types are named after
a hash of the whole molecule, so two polymers cannot share one. GAFF types are
shared classes such as `c3`. If two polymers each had an estimate for the same
bonded class, both would be kept, and OpenMM would silently use whichever came
first.

**Cell-wide measurements work on a blend.** Density, enthalpy, the glass
transition, the elastic constants, tensile strength and stress relaxation are
all measured over the whole cell.

**Per-chain measurements refuse a blend.** Chain dimensions, `g(r)`, `S(q)`,
centre-of-mass displacement and end-to-end relaxation all read every molecule
as a copy of one chain. A blend would mix the polymers up, so these refuse it
rather than average over the wrong atoms.
- The manifest records the polymers under `box.species`.
- `--analyse` skips the structure report and says why.
- The displacement half of the melt-equilibration verdict needs these
  measurements too, so on a blend it becomes a note.

**The chains start well mixed and stay mixed.** packmol places them at
random, and polymers demix over times far beyond molecular dynamics. A blend
here is a mixed cell, not a phase-separated morphology.

## Machine-learned potentials: TurboMACE

A [TurboMACE](https://github.com/SMTG-Bham/TurboMACE) model takes over the
interactions of a cell built here. `use_turbomace` converts a run context, so a
classically equilibrated state can start a MACE run (the
[README](../README.md#machine-learned-potentials) shows that route);
`build_melt` and `build_blend` take `potential` to build under the model from
the start, and so does `--turbomace` on the command line:

```python
from openmmpolymer import ChainSpec, TurboMACESpec, build_melt

chain, run = build_melt(
    ChainSpec(
        monomer_smiles="[*]CC[*]", degree_of_polymerization=20, residue_name="PE"
    ),
    n_chains=40,
    directory="pe-mace",
    target_density_g_cm3=0.85,
    potential=TurboMACESpec("MACE-OFF23_small.tmace", precision="fp32"),
)
```

```bash
openmmpolymer "[*]CC[*]" --turbomace MACE-OFF23_small.tmace --turbomace-precision fp32 -o pe-mace
```

**What is replaced and what is kept.** Every interaction force goes. The
particles, masses (hydrogen repartitioning included), constraints, cell and
centre-of-mass remover stay, and one `openmm.PythonForce` evaluates the model on
the whole periodic cell at every step. A zero-stiffness bond force over the
topology keeps each chain one OpenMM molecule, so the barostat still moves
chains rigidly and the stress is still the molecular virial. Constraint
lengths stay the force field's X-H equilibrium lengths and MACE sets
everything else; the timestep follows the same constraint rules as for the
force field.

**The model is part of the fingerprint.** The serialised System records the
model's absolute path, its SHA-256, the precision and the atomic numbers. A run
resumes only under the same file: a replaced or missing model stops the next
stage with a message that says so, and a directory built under one model
refuses another, or none. That is why the classical and MACE runs above live in
separate directories.

**Chosen at run time, not recorded.** TurboMACE runs on CUDA when its build has
it and a GPU is visible, else on the CPU; `CUDA_VISIBLE_DEVICES=` sends OpenMM
and TurboMACE alike to the CPU. fp32, the default, suits consumer GPUs, whose
double precision runs at a small fraction of their single precision. fp64 is a
different Hamiltonian as far as resume is concerned.

**What it refuses.** Elements the model was not trained on; polar models, whose
long-range electrostatics need the cell's total charge; and a System that
already carries virtual sites or a barostat.

**Energies are absolute.** MACE energies include the atomic reference energies,
so a polyethylene cell reports a potential energy near -10⁸ kJ/mol. Only
differences mean anything, and nothing here reads the absolute value.

**Cost.** With MACE-OFF23 small in fp32 on an RTX 4080 SUPER, a 3100-atom
polyethylene cell takes about 3.9 ms a step, 0.45 ms of it OpenMM passing
positions and forces through Python. The force field runs the same cell far
faster, so packing relief, compression and annealing are better done
classically and handed over, as `examples/mace_off_melt.py` does.

## Measuring properties

Every measurement follows the same pattern:

- It equilibrates the cell once, at the measurement conditions, and branches
  every pass and replica from that one equilibrated cell with fresh
  velocities. Replica spread is trajectory variability at one starting
  structure, not uncertainty over morphologies.
- It records what it was asked for before any dynamics. A rerun resumes only
  with the same request and intact states; `resume=False` reruns everything.
  Long ladders are split into stages, so an interrupted scan resumes mid-way.
- `max_total_ns` prices the whole scan and refuses an over-budget initial
  estimate before anything is written.
  The command line prints that price first, and `--dry-run` stops once the
  cell is built.
- Every result carries `resolved` and `notes`. Unresolved means the data did
  not support a number - a fit that found a corner in noise, a curve that
  never failed, a replica that is missing - and the headline is then `None`.
- `analyse_*` rereads a finished directory without running dynamics, and
  `write_*_report` writes its JSON and figures to `<run>/analysis`.
  CLI measurement runs write these reports automatically, including
  `mechanics.json` for `--protocol modulus`, `relaxation.json` for
  `--protocol relax`, and `tg.json` for single- and multiple-rate Tg scans.
  `--no-figures` keeps the JSON and skips plots; `--figure-format` chooses
  the plot format.
  `openmmpolymer --analyse RUN_DIR` works out from what a directory recorded
  which reports it can produce - a quench gets a glass transition, a heating
  scan a melting report, a tensile ladder its yield, breaking or elongation
  report, any other deformation its mechanical report, a step strain its
  relaxation report, any stage with coordinates a structure report - and never
  modifies the manifest.
- Molecular dynamics rates are some ten decades faster than experiment, so
  every number is an apparent one at its rate, and the rate travels with it.

While a stage runs, OpenMM periodically saves a portable XML State to
`<stage>.restart.xml`, replacing the previous snapshot safely. The completed
stage writes `<stage>.state.xml`, which the manifest uses for automatic resume;
an interrupted stage is rerun from its recorded input. The periodic snapshot
is available for manual recovery and is kept separate from that completed
state.

A stage that failed can be rerun with corrected settings by calling
`run_protocol` again; one that finished is reused only under the settings it
ran with. The command line and the scans compare the settings of the whole run,
so they refuse a changed one, and it needs a new output directory. A run
directory can be moved or renamed, and is then read and resumed from where it
is.

### Glass transition

Resolving a transition to a few kelvin needs small steps and long holds, and
paying for that from the melt all the way down is most of the cost for none of
the answer. `run_tg_scan` goes down twice: a coarse ladder to find the break,
then a fine one across a window centred on it.

```python
from openmmpolymer import TgSpec, analyse_tg, run_tg_scan, write_tg_report

result = run_tg_scan(
    run,
    "run",
    spec=TgSpec(melt_temperature_k=650.0, t_floor_k=150.0, npt_trajectory_ps=10.0),
    chain_backbone=chain.backbone,
    atoms_per_chain=chain.n_atoms,
)
print(result.temperature_k, result.fine_schedule.cooling_rate_k_per_ns)
write_tg_report(analyse_tg("run"))
```

The fine pass starts from a state the coarse pass saved on the way past, not
from the melt and not from the bottom of the coarse ladder: a glass remembers
how it was cooled, and a window entered by reheating a solid measures a
different thermal history. The scan refuses to guess - if the coarse fit found
a corner in noise it stops and says so, and `tg_approx_k` names the window
yourself. `cooling_rate_series` repeats the fine window at several rates from
that one configuration, and `cooling_rate_extrapolation` fits how the
transition moves, as a straight line in log rate or in the
Vogel-Fulcher-Tammann form (`wlf_constants` converts to WLF). Extrapolating to
a calorimeter's 10 K/min is about ten decades, so it is always unresolved; the
measured shift per decade of rate is the robust number.

The initial Tg cost is an upper estimate with all coarse waypoints intact:
it allows up to one coarse temperature step above the fine window. With
default settings it quotes up to 115.11 ns; a coarse Tg of 420 K starts the
fine pass at the 500 K waypoint and needs 112.11 ns. Before any fine pass runs,
the scan checks the resolved total against `max_total_ns` again, including
all requested cooling rates and any shared fallback pre-cool. Missing
waypoints on resume can therefore cause a budget refusal before fine dynamics.

`stage_ps` targets the size of resumable Tg stages. Each stage keeps at least
two temperature holds together so analysis can recognise cooling; a short
final chunk is merged with its predecessor. These stages can exceed the
target, without adding any holds or changing the total simulation time.

```bash
openmmpolymer '[*]CC[*]' -n 30 -c 40 -r PE --protocol tg --check-melt -o run -v
```

### Melting temperature

Melting needs a crystalline or semicrystalline starting cell, which the
monomer-to-melt workflow does not make. Prepare the crystal separately, with a
force field appropriate for its solid phase, and `run_tm_scan` equilibrates it
below the expected melting range and heats it through a temperature ladder at
fixed pressure.

```python
from openmmpolymer import (
    TmSpec,
    analyse_melting,
    load_crystal,
    run_tm_scan,
    write_melting_report,
)

crystal_run = load_crystal("crystal.pdb", "system.xml")
result = run_tm_scan(
    crystal_run,
    "melting",
    crystalline=True,
    spec=TmSpec(t_start_k=250.0, t_end_k=650.0, step_k=10.0, hold_ps=1000.0),
)
print(result.temperature_k, result.bracket_k, result.resolved)
write_melting_report(analyse_melting("melting"))
```

`crystalline=True` is your declaration about the starting structure, not a
check of it. The scan looks for a coincident jump in specific volume and
enthalpy; smooth expansion, a glass-transition kink or conflicting signals
stay unresolved. The temperature reported is the midpoint of a sampled heating
bracket - an apparent melting point at that heating rate, which superheating,
cell size, morphology and the force field can all shift. Inspect the loss of
order (`trajectory_ps` saves coordinates) and repeat with other starting
configurations.

`load_crystal` takes the prepared PDB, with its periodic box and bonds, and an
OpenMM `XmlSerializer` System in the same atom order with no thermostat or
barostat, and checks them before anything runs. Molecules must have equal
atom counts in contiguous blocks. The command line takes the same two files:

```bash
openmmpolymer --protocol tm --crystal-pdb crystal.pdb --system-xml system.xml \
  --t-start 250 --t-end 650 --step-k 10 --hold-ps 1000 \
  --tm-trajectory-ps 10 --max-total-ns 50 -o melting
openmmpolymer --analyse melting
```

`--state-in` starts from a saved State of the same crystal. Pressure control is
anisotropic by default, so the three box lengths relax independently;
`--tm-barostat isotropic` holds their ratios.

### Elastic constants

OpenMM has no continuous deformation, so a strain rate is a staircase: scale
the cell by one increment, let it relax under a barostat holding the other two
axes at pressure, read the stress, repeat. `run_modulus_scan` walks that
ladder, and three more passes beside it.

```python
from openmmpolymer import (
    ModulusSpec,
    analyse_mechanics,
    run_modulus_scan,
    write_mechanical_report,
)

report = run_modulus_scan(
    run,
    "run",
    spec=ModulusSpec(temperature_k=298.15, max_strain=0.05),
    chain_backbone=chain.backbone,
    atoms_per_chain=chain.n_atoms,
)
print(report.youngs.modulus_mpa, report.replica_spread_mpa, report.resolved)
write_mechanical_report(analyse_mechanics("run"))
```

`E` and `nu` come from the extension, `K` from a pressure ladder up and back
down, and `G` from a shear ladder, each measured rather than derived. For an
isotropic solid those four constants are two, so the gap between the measured
`K` and `G` and the ones `E` and `nu` imply checks all of them at once. The
load pass is an independent estimate of `E`: it imposes a known stress with an
anisotropic barostat and measures the box, with no virial anywhere, and
`method_gap` reports how far the two methods disagree.

```bash
openmmpolymer '[*]CC[*]' -n 30 -c 40 -r PE --protocol modulus -t 298 -o run -v
```

`--skip bulk shear` leaves out the passes you do not need. Which side of Tg
298 K falls on is a property of the polymer, and nothing here knows it: above
Tg the stiffness is entropic, far smaller and far slower to relax than a 50 ps
hold allows, and an unresolved modulus on a melt is the honest answer.

### Tensile strength: yield, breaking and elongation at break

`run_yield_scan`, `run_breaking_scan` and `run_elongation_scan` share one
engine. Each extends replicas from the equilibrated cell in compounding
increments while the transverse dimensions relax at the set pressure; a
replica's ladder is split into resumable chunks that share one unstrained
reference box. The recorded stress is the instantaneous Cauchy stress, so the
reports convert the differential stress (axial minus mean transverse) to
nominal stress with the measured transverse area ratio `A / A0` rather than
assuming constant volume. The supported force fields have
[fixed harmonic bonds](https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html#harmonicbondforce),
so none of this models covalent fracture: a loss of stress is chains sliding
or separating. Report temperature, strain rate, criterion, force field, chain
length and cell size with every number.

```python
from openmmpolymer import BreakingSpec, ElongationSpec, YieldSpec
from openmmpolymer import run_breaking_scan, run_elongation_scan, run_yield_scan

yield_report = run_yield_scan(run, "yield_run", spec=YieldSpec(temperature_k=298.15))
breaking = run_breaking_scan(run, "breaking_run", spec=BreakingSpec(trajectory_ps=10.0))
elongation = run_elongation_scan(run, "elongation_run", spec=ElongationSpec())
print(yield_report.strength_mpa, breaking.strength_mpa, elongation.elongation_percent)
```

- **Yield** is an apparent offset proof stress: an elastic line fitted between
  `fit_min_strain` and `fit_max_strain` (at least five points, passing its
  quality checks), shifted by `offset_strain` (0.2% by default); the yield
  point is its first later crossing with the curve, interpolated within the
  sampled bracket. Without an unloading measurement this does not establish
  permanent deformation - see
  [Instron's offset yield definition](https://www.instron.com/en/resources/glossary/offset-yield-strength/).
- **Breaking strength** is the peak nominal stress, confirmed only when the
  curve ends with `confirmation_steps` consecutive holds at or below
  `failure_fraction` of the peak (three at or below half, by default). A
  curve still rising, one that recovers, or one that never drops that far
  stays unresolved.
- **Elongation at break** is `100 (L_break - L0) / L0` at the *first* hold of
  that confirmed terminal drop, with `L0` the equilibrated length - distinct
  from the strain at the peak. The preceding hold and the first low hold form
  `break_bracket`; nothing is interpolated, and the maximum imposed strain is
  never substituted for a break that did not happen.

A missing or incomplete replica leaves the headline `None`, while the curves
and diagnostics that were recorded are kept, and reanalysis always uses the
criterion the scan recorded.

```bash
openmmpolymer '[*]CC[*]' -n 30 -c 40 -r PE --protocol yield -t 298 \
  --yield-max-strain 0.3 --yield-replicas 3 -o yield_run -v
openmmpolymer '[*]CC[*]' -n 30 -c 40 -r PE --protocol breaking -t 298 \
  --breaking-max-strain 1.0 --failure-fraction 0.5 --confirmation-steps 3 \
  --breaking-trajectory-ps 10 -o breaking_run -v
openmmpolymer '[*]CC[*]' -n 30 -c 40 -r PE --protocol elongation -t 298 \
  --elongation-max-strain 1.0 -o elongation_run -v
openmmpolymer --analyse breaking_run
```

Each protocol has its own `--<name>-strain-increment`, `-max-strain`,
`-relax-ps`, `-replicas`, `-samples-per-step`, `-stage-ps` and
`-trajectory-ps`; strains are fractions, and increments compound.

### Stress relaxation

A modulus says how hard the cell pushes back; a relaxation modulus says how
long it keeps pushing. `run_relaxation_scan` equilibrates, applies one affine
step strain, locks the box and watches the stress decay.

```python
from openmmpolymer import (
    RelaxationSpec,
    analyse_relaxation,
    run_relaxation_scan,
    write_relaxation_report,
)

report = run_relaxation_scan(
    run,
    "run",
    spec=RelaxationSpec(temperature_k=298.15, step_strain=0.03, relax_ps=50_000.0),
)
print(report.kww.beta, report.kww.mean_tau_ps, report.prony.equilibrium_mpa)
write_relaxation_report(analyse_relaxation("run"))
```

What comes back is `G(t)`. For an isotropic solid the differential stress
`σ_zz − (σ_xx + σ_yy)/2` is exactly `2G(ε_axial − ε_lateral)`, so a tensile
step measures the shear modulus with no assumption about Poisson's ratio;
`E(t) = 2(1 + ν)G(t)` is derived, and `mode="shear"` reads `G(t)` off the
off-diagonal directly. Two fits read it, both in numpy: a stretched exponential
(KWW) and a Prony series with non-negative weights. Each fit stops where the
decay sinks into its own error bars, the figure marks the scatter of a
baseline measured before the strain (`noise_floor_mpa`), a run that stops
before the decay does reports `plateau_reached` False, and
replicas are what make the fast end mean anything - turn `n_replicas` up
before `sample_every_ps` down. A relaxation modulus is a material property only
inside the linear region, and `linearity_strains` repeats the measurement at
other strains to check.

Shear planes use `(driven, gradient)` axes and support `(0, 1)`, `(0, 2)`,
and `(1, 2)`. Reversed pairs are rejected before dynamics because the current
shear construction must preserve
[OpenMM's reduced box form](https://docs.openmm.org/latest/userguide/theory/05_other_features.html#periodic-boundary-conditions).

```bash
openmmpolymer '[*]CC[*]' -n 30 -c 40 -r PE --protocol relax -t 298 \
  --step-strain 0.03 --linearity-strains 0.01,0.06 -o run -v
```

### Structure

```python
from openmmpolymer import analyse_structure, write_structure_report

report = analyse_structure("run", backbone=chain.backbone)
print(report.distribution.first_peak_nm, report.conformation.mean.characteristic_ratio)
write_structure_report(report)
```

Every stage leaves its closing structure, and a stage asked for a trajectory
leaves frames. `analyse_structure` reads the last stage with a trajectory, or
failing that the last closing snapshot, and measures what that stage supports:
the intermolecular `g(r)` and the structure factor always; `<R²>`, `Rg`, the
characteristic ratio and the persistence length when the backbone is known;
centre-of-mass displacement and end-to-end relaxation only from a trajectory.
What cannot be measured becomes a note. `g(r)` and `S(q)` are capped at 50 and
8 frames, because past that they stop changing and `S(q)` is expensive.

```bash
openmmpolymer --analyse run --backbone 0,1,4,5
openmmpolymer --analyse run --structure-stage 05_npt --stride 4
```

## Rate dependence

Fast deformation leaves less time for stress to relax, and fast cooling traps
a glass higher. `run_property_rate_scan` measures one property at three or more
rates from one common prepared state - keeping the ladder, criterion and
preparation fixed and changing only the hold per step - and
`analyse_property_rates` fits how it moves and evaluates that at a target rate.

| `property_name` | Measured quantity | Value unit | Rate unit | Scan spec / CLI protocol |
| --- | --- | --- | --- | --- |
| `youngs_modulus` | Young's modulus from extension | MPa | strain/ns | `ModulusSpec` / `modulus` |
| `poisson_ratio` | Transverse/axial strain ratio | dimensionless | strain/ns | `ModulusSpec` / `modulus` |
| `shear_modulus` | Shear modulus | MPa | strain/ns | `ModulusSpec` / `modulus` |
| `bulk_modulus` | Bulk modulus | MPa | bar/ns | `ModulusSpec` / `modulus` |
| `load_modulus` | Young's modulus under applied stress | MPa | bar/ns | `ModulusSpec` / `modulus` |
| `yield_strength` | Apparent offset yield strength | MPa | strain/ns | `YieldSpec` / `yield` |
| `yield_strain` | Strain at the offset yield event | strain | strain/ns | `YieldSpec` / `yield` |
| `breaking_strength` | Apparent ultimate tensile strength | MPa | strain/ns | `BreakingSpec` / `breaking` |
| `elongation_at_break` | Apparent elongation at break | % | strain/ns | `ElongationSpec` / `elongation` |
| `glass_transition` | Glass transition on cooling | K | K/ns | `TgSpec` / `tg` |
| `melting_temperature` | Apparent melting on heating | K | K/ns | `TmSpec` / `tm` |

```python
from openmmpolymer import (
    ModulusSpec,
    analyse_property_rates,
    run_property_rate_scan,
    validate_property_rate_scan,
    write_rate_report,
)

spec = ModulusSpec(temperature_k=298.15, n_replicas=3)
plan = validate_property_rate_scan(
    spec, (100.0, 500.0, 2000.0), property_name="bulk_modulus", target_rate=10.0
)
print(plan.total_ns)  # the common preparation and every rate and replica
report = run_property_rate_scan(
    run,
    "bulk_rates",
    property_name="bulk_modulus",
    hold_times_ps=(100.0, 500.0, 2000.0),
    target_rate=10.0,
    spec=spec,
)
write_rate_report(report)

# Finished runs, or a scan root that expands to its rate runs, can be reanalysed.
report = analyse_property_rates(
    ["bulk_rates"], property_name="bulk_modulus", target_rate=10.0
)
```

Both `log_linear` (`value = v_ref + b log10(rate / rate_ref)`) and
`power_law` (`value = v_ref (rate / rate_ref)^b`) fits are attempted. Each reports its value at the target
rate with a standard error that propagates the measurement errors and the fit
scatter, and the sensitivity per decade of rate at the reference rate - the
number that was measured rather than extrapolated. Neither is a zero-rate or
equilibrium value, and logarithmic rate dependence can fail at the fastest
rates ([Nazarychev et al., Soft Matter
(2016)](https://pubs.rsc.org/en/content/articlehtml/2016/sm/c6sm00230g)).
Unresolved inputs, unknown uncertainty, poor fits, implausible bounds or
trends, and extrapolation beyond `max_extrapolation_decades` (2.0) remain
unresolved, so a laboratory target many decades away is always unresolved.
Choose a target near the slowest rate you measured.

A yield or break that never happened is kept as missing rather than dropped,
so a fit cannot quietly use only the rates that succeeded. The mechanical
scans take their replica count from the spec; the thermal ones from an
`n_replicas` argument. A Tg rate scan walks the full coarse ladder at every
rate - the adaptive fine window has no place in a comparison across rates.

For thermal scans the rate is `1000 * step_k / hold_ps` in K/ns; cooling-rate
effects need material-specific validation before comparison with experiment
([an epoxy network's specific volume against cooling
rate](https://pubs.acs.org/doi/abs/10.1021/acs.macromol.7b01303)), and heating
may superheat a crystal, so a heating-rate correction cannot establish
equilibrium melting ([a molecular-dynamics study of superheating against
heating rate](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.68.134206)).
Pressure ramps count total ladder distance over total hold time. Rates are in
the units in the table: multiply a strain rate in s^-1 by `1e-9`.

```bash
openmmpolymer '[*]CC[*]' -n 30 -c 40 -r PE --protocol modulus -t 298 \
  --rate-property bulk_modulus --rate-hold-times 100,500,2000 \
  --target-property-rate 10 -o bulk_rates
openmmpolymer --analyse elongation_fast elongation_medium elongation_slow \
  --rate-property elongation_at_break --target-property-rate 0.0002
```

## Observation-window convergence

A quantity read off a trajectory or a relaxation curve also needs a window
check: `analyse_convergence` compares estimates from increasing fractions of a
saved run.

| Measurement | Checked quantities | Evidence required |
| --- | --- | --- |
| State-data series | Density, temperature, potential energy | Stable prefix means and tail blocks; enough autocorrelation-adjusted samples |
| Chain dimensions | Mean `Rg`, mean `<R²>` | The same |
| Structural refits | Persistence length, characteristic ratio | Stable refits; the backbone correlation must decay |
| Chain dynamics | Diffusion coefficient, end-to-end relaxation time | Stable refits; diffusive MSD or decorrelation actually observed |
| Pair and reciprocal structure | `g(r)` and `S(q)` peak position and height | Fixed grids and sampling; agreement of disjoint tail blocks |
| Stress relaxation | Equilibrium modulus, KWW mean time, viscosities | Stable decay refits; the relevant tail observed |

```python
from openmmpolymer import analyse_convergence, write_convergence_report

convergence = analyse_convergence("run", stage="05_npt", backbone=chain.backbone)
write_convergence_report(convergence, output_dir="run/convergence_analysis")
```

```bash
openmmpolymer --analyse run --convergence --convergence-stage 05_npt \
  --window-fractions .25,.5,.75,1 -o convergence_analysis
```

`time_window_convergence` and `relaxation_window_convergence` check a raw
series or an existing `RelaxationCurve`, and `structural_window_convergence`
takes an `open_run` ensemble with explicit frame caps: at the default caps
and `min_frames`, the `g(r)` and `S(q)` peaks can never resolve, so
`analyse_convergence` always leaves them unresolved. Window differences are
stability diagnostics, not standard
errors; a snapshot cannot establish convergence, and none of these checks
proves equilibrium.

## Things worth knowing

**Strain is applied per atom, not per molecule.** A barostat moves whole
molecules for a volume change, but a polymer's stiffness comes from chains
being stretched, so a deformation scales every atom and `applyConstraints`
repairs the constrained bonds before anything reads an energy.

**The barostat scales molecules rigidly.** Per-atom scaling with constraints
on violates them: on a 30-chain polyethylene cell at 600 K and 1000 bar, rigid
scaling settles at 0.71 g/cm³ and per-atom scaling falls to 0.14 and keeps
going, so it is refused while constraints are on.

**The instantaneous pressure fluctuates enormously**, and that is the dominant
source of error in every mechanical measurement here. Stress is sampled
densely through each hold, averaged over its second half and repeated across
replicas; where the spread does not support the number, `resolved` is False.

**Cell size is checked against the compressed density.** OpenMM refuses a
cutoff over half the box, and refuses it again mid-run once the barostat has
shrunk the cell; `check_target_density` catches that before anything long
starts and says how much more material is needed.

**OpenFF Sage warns about preset charges** on every run, because it carries
virtual-site parameters. It matters only if the polymer gets virtual sites -
`PolymerForceField.virtual_site_residues` says whether it did.

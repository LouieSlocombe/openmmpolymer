"""Tests for building a polymer chain as one molecule."""

from __future__ import annotations

import logging
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rdkit import Chem

from openmmpolymer import chain
from openmmpolymer._seeds import derive_seed
from openmmpolymer.chain import (
    ChainError,
    ChainResult,
    ChainSpec,
    _atom_names,
    _characteristic_ratio,
    _mean_bond_length_nm,
    _radius_of_gyration_nm,
    _trans_fraction,
    assemble_chain,
    build_chain,
)
from openmmpolymer.protocols import _chain_dimension_sums

PE = "[*]CC[*]"
PS = "[*]CC([*])c1ccccc1"
PLA = "[*]OC(C)C(=O)[*]"

PE12 = ChainSpec(
    monomer_smiles=PE, degree_of_polymerization=12, residue_name="PE", seed=5
)


@pytest.fixture(scope="module")
def pe12(tmp_path_factory: pytest.TempPathFactory) -> ChainResult:
    """Four grown conformers of a twelve-unit polyethylene, built once."""
    return build_chain(
        PE12, "chain", n_conformers=4, output_dir=tmp_path_factory.mktemp("pe12")
    )


def _conformer(sdf_path: str) -> Any:
    """A written conformer, hydrogens and all."""
    return Chem.MolFromMolFile(sdf_path, removeHs=False)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        # forcefill truncates to three characters, and a collision is fatal.
        ({"residue_name": "POLY"}, "one to three characters"),
        # Residue names go into a PDB column and an XML attribute.
        ({"residue_name": "P-E"}, "alphanumeric"),
        ({"degree_of_polymerization": 0}, "degree_of_polymerization"),
        # A typo fails at construction rather than silently doing nothing.
        ({"tacticity": "isotatic"}, "tacticity"),
    ],
)
def test_a_malformed_spec_is_refused_at_construction(
    changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ChainSpec(monomer_smiles=PE, **changes)


def test_units_are_joined_head_to_tail_and_capped() -> None:
    """A ten-unit polyethylene is icosane: every attachment point consumed."""
    molecule = assemble_chain(ChainSpec(monomer_smiles=PE, degree_of_polymerization=10))
    assert Chem.MolToSmiles(molecule) == "C" * 20
    styrene = assemble_chain(ChainSpec(monomer_smiles=PS, degree_of_polymerization=4))
    assert "*" not in Chem.MolToSmiles(styrene)


@pytest.mark.parametrize(
    ("smiles", "message"),
    [
        # Anything but two is not a linear repeat unit.
        ("CC", "exactly two"),
        ("[*]C(C[*]", "not valid SMILES"),
        # Both on one atom leaves no backbone bond to build a frame on.
        ("[*]C(C)(C)[*]", "same atom"),
    ],
)
def test_a_malformed_monomer_is_refused_by_name(smiles: str, message: str) -> None:
    with pytest.raises(ChainError, match=message):
        assemble_chain(ChainSpec(monomer_smiles=smiles))


def test_hydrogen_cap_on_a_carbonyl_is_refused() -> None:
    """Capping a polyester with H makes an aldehyde, not an acid."""
    with pytest.raises(ChainError, match="carbonyl carbon"):
        assemble_chain(ChainSpec(monomer_smiles=PLA, degree_of_polymerization=3))


def test_an_explicit_cap_gets_the_polyester_built() -> None:
    """Naming the cap is all that is needed once the default is refused."""
    molecule = assemble_chain(
        ChainSpec(monomer_smiles=PLA, degree_of_polymerization=3, tail_cap="[*]O")
    )
    assert Chem.MolToSmiles(molecule).count("O") == 7


@pytest.mark.parametrize(
    ("cap", "message"),
    [
        # A cap with two would extend the chain rather than close it.
        ("[*]C[*]", "exactly one"),
        ("[*]C(", "not valid SMILES"),
    ],
)
def test_a_malformed_cap_is_refused(cap: str, message: str) -> None:
    with pytest.raises(ChainError, match=message):
        assemble_chain(
            ChainSpec(monomer_smiles=PE, degree_of_polymerization=2, head_cap=cap)
        )


@pytest.mark.parametrize(
    ("monomer", "tacticity", "distinct_tags"),
    [
        (PS, "isotactic", 1),
        (PS, "syndiotactic", 2),
        # Polyethylene has nothing to set, and that is not an error.
        (PE, "isotactic", 0),
    ],
)
def test_tacticity_sets_the_backbone_stereocentres(
    monomer: str, tacticity: str, distinct_tags: int
) -> None:
    molecule = assemble_chain(
        ChainSpec(
            monomer_smiles=monomer, degree_of_polymerization=6, tacticity=tacticity
        )
    )
    Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
    tags = {
        atom.GetChiralTag()
        for atom in molecule.GetAtoms()
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    }
    assert len(tags) == distinct_tags


@pytest.mark.parametrize("tacticity", chain.TACTICITIES)
@pytest.mark.parametrize("specified", [True, False])
@pytest.mark.parametrize("has_backbone_centre", [True, False])
@pytest.mark.parametrize("n_units", [None, 3])
def test_tacticity_preserves_side_chain_and_cap_stereochemistry(
    tacticity: str,
    specified: bool,
    has_backbone_centre: bool,
    n_units: int | None,
) -> None:
    """Only the path between attachment anchors is controlled by tacticity."""
    stereo = "@" if specified else ""
    side_chain = f"[C{stereo}H:11](F)Cl"
    monomer = (
        f"[*]O[CH:10]({side_chain})C(=O)[*]"
        if has_backbone_centre
        else f"[*]CC({side_chain})=CC[*]"
    )
    spec = ChainSpec(
        monomer_smiles=monomer,
        degree_of_polymerization=6,
        tacticity=tacticity,
        head_cap=f"[*]C[C{stereo}H:21](F)Cl",
        tail_cap=f"[*]C[C{stereo * 2}H:22](F)Cl",
        seed=7,
    )
    molecule = assemble_chain(spec, n_units=n_units)
    units = spec.degree_of_polymerization if n_units is None else n_units
    backbone = set(chain.backbone_path(molecule, units))
    cw = Chem.ChiralType.CHI_TETRAHEDRAL_CW
    ccw = Chem.ChiralType.CHI_TETRAHEDRAL_CCW
    unspecified = Chem.ChiralType.CHI_UNSPECIFIED
    expected = {11: ccw, 21: ccw, 22: cw}
    counts = dict.fromkeys(expected, 0)
    backbone_tags = []
    for atom in molecule.GetAtoms():
        mapped = atom.GetAtomMapNum()
        if mapped in expected:
            counts[mapped] += 1
            assert atom.GetIdx() not in backbone
            assert atom.GetChiralTag() == (
                expected[mapped] if specified else unspecified
            )
            if specified:
                assert atom.GetProp("_CIPCode") == ("S" if mapped == 22 else "R")
            else:
                assert not atom.HasProp("_CIPCode")
        elif mapped == 10:
            assert atom.GetIdx() in backbone
            # This centre is inside the repeat unit, rather than an anchor.
            assert not atom.HasProp("_omp_head_anchor")
            assert not atom.HasProp("_omp_tail_anchor")
            backbone_tags.append(atom.GetChiralTag())
        else:
            assert atom.GetChiralTag() == unspecified
    assert counts == {11: units, 21: 1, 22: 1}
    assert len(backbone_tags) == (units if has_backbone_centre else 0)
    if has_backbone_centre:
        if tacticity == "isotactic":
            assert backbone_tags == [cw] * units
        elif tacticity == "syndiotactic":
            assert backbone_tags == [cw, ccw] * (units // 2) + [cw] * (units % 2)
        else:
            assert all(tag in (cw, ccw) for tag in backbone_tags)
            assert Chem.MolToSmiles(molecule) == Chem.MolToSmiles(
                assemble_chain(spec, n_units=n_units)
            )


#: Monomers whose SMILES write stereocentres where a build used to lose them,
#: with the tail cap each needs.
WRITTEN_STEREO = {
    # On the tail anchor, written with the dummy before the ring and after it:
    # joining units inverted one spelling and not the other.
    "tail-anchor": ("[*]C[C@H]([*])c1ccccc1", None),
    "tail-anchor-dummy-last": ("[*]C[C@@H](c1ccccc1)[*]", None),
    # On a head anchor the hydrogen cap closes.
    "capped-head-anchor": ("[*][C@](C)(F)CC[*]", None),
    # Inside the unit, on the backbone: poly(L-lactide).
    "in-unit": ("[*]O[C@@H](C)C(=O)[*]", "[*]O"),
    # Four on the backbone path through a bicyclic: an isosorbide carbonate.
    "isohexide": ("[*]O[C@@H]1CO[C@@H]2[C@H](OC([*])=O)CO[C@H]12", "[*]O"),
    # A ketal-linked sugar, with centres on the backbone, off it and on a
    # tail anchor that sits in a ring.
    "sugar-ketal": ("[*]OC[C@@H]1O[C@@]2(C)OC[C@H]([*])[C@@H]2O1", None),
}


def _zipped(spec: ChainSpec, units: int) -> str:
    """The capped chain joined by RDKit's ``molzip``, which keeps written stereo.

    A route to the right answer independent of :func:`assemble_chain`.
    """
    pieces = []
    for unit in range(units):
        piece = Chem.RWMol(Chem.MolFromSmiles(spec.monomer_smiles))
        head, tail = chain._dummies(piece)
        piece.GetAtomWithIdx(head).SetAtomMapNum(100 + unit)
        piece.GetAtomWithIdx(tail).SetAtomMapNum(101 + unit)
        pieces.append(piece)
    for cap, label in ((spec.head_cap, 100), (spec.tail_cap, 100 + units)):
        piece = Chem.RWMol(
            Chem.MolFromSmiles(cap or chain.HYDROGEN_CAP, sanitize=cap is not None)
        )
        piece.GetAtomWithIdx(chain._dummies(piece)[0]).SetAtomMapNum(label)
        pieces.append(piece)
    combined = pieces[0]
    for piece in pieces[1:]:
        combined = Chem.CombineMols(combined, piece)
    # A hydrogen cap that defined a double bond's stereo goes too: the end
    # then carries two hydrogens and the bond has none. Any, because the
    # stubs give each attribute the parameters' type.
    params: Any = Chem.RemoveHsParameters()
    params.removeDefiningBondStereo = True
    zipped = Chem.RemoveHs(Chem.molzip(combined), params)
    # A round trip drops tags left on centres the joins made non-chiral.
    return Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(zipped)))


@pytest.mark.parametrize("tacticity", chain.TACTICITIES)
@pytest.mark.parametrize(
    ("monomer", "tail_cap"), WRITTEN_STEREO.values(), ids=WRITTEN_STEREO.keys()
)
def test_written_stereochemistry_survives_assembly(
    monomer: str, tail_cap: str | None, tacticity: str
) -> None:
    """Every unit keeps the configuration its SMILES writes, in every mode.

    Tacticity sets only the backbone centres the SMILES leaves open, and
    neither joining units nor capping an end may change what a written chiral
    tag means.
    """
    spec = ChainSpec(
        monomer_smiles=monomer,
        degree_of_polymerization=4,
        tacticity=tacticity,
        tail_cap=tail_cap,
    )
    assert Chem.MolToSmiles(assemble_chain(spec)) == _zipped(spec, 4)


@pytest.mark.parametrize("monomer", ["[*][Si](C)(C)O[*]", "[*][C@H](C)CC[*]"])
def test_a_hydrogen_cap_on_a_bracket_atom_is_a_hydrogen(monomer: str) -> None:
    """A bracket atom's hydrogen count is fixed: dropping the dummy left a radical."""
    molecule = assemble_chain(ChainSpec(monomer_smiles=monomer))
    assert not any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms())


#: Monomers whose SMILES give a double bond's geometry with a ``/`` or ``\``
#: a build used to drop, with the caps each needs.
WRITTEN_DOUBLE_BONDS = {
    # The dummy is the stereo atom at the tail end, or at the head end.
    "trans-ppv": ("[*]c1ccc(cc1)/C=C/[*]", None, None),
    "cis-ppv": ("[*]c1ccc(cc1)/C=C\\[*]", None, None),
    "trans-ppv-head": ("[*]/C=C/c1ccc([*])cc1", None, None),
    # The dummy carries the only direction at its end without being the
    # stereo atom there.
    "trisubstituted": ("[*]/C(C)=C(/F)C[*]", None, None),
    # Conjugated, so one direction serves two bonds across the junction.
    "polyacetylene": ("[*]/C=C/C=C/[*]", None, None),
    "alternating-diene": ("[*]/C=C\\C=C/[*]", None, None),
    # Fumarate and maleate polyesters.
    "fumarate": ("[*]C(=O)/C=C/C(=O)OCCO[*]", "[*]OC", None),
    "maleate": ("[*]C(=O)/C=C\\C(=O)OCCO[*]", "[*]OC", None),
    # Beside a written stereocentre.
    "beside-a-centre": ("[*]/C=C/[C@H](C)[*]", None, None),
    # On a cap.
    "cap": ("[*]CC[*]", None, "[*]/C=C/F"),
}


@pytest.mark.parametrize(
    ("monomer", "head_cap", "tail_cap"),
    WRITTEN_DOUBLE_BONDS.values(),
    ids=WRITTEN_DOUBLE_BONDS.keys(),
)
def test_written_double_bond_geometry_survives_assembly(
    monomer: str, head_cap: str | None, tail_cap: str | None
) -> None:
    """A dummy that defines a double bond's E/Z must not take it away with it."""
    spec = ChainSpec(
        monomer_smiles=monomer,
        degree_of_polymerization=3,
        head_cap=head_cap,
        tail_cap=tail_cap,
    )
    assert Chem.MolToSmiles(assemble_chain(spec)) == _zipped(spec, 3)


def test_a_hydrogen_cap_hands_a_double_bond_to_the_other_neighbour() -> None:
    """The end's other substituent takes over, on the far side from the cap.

    RDKit's own perception never makes a dummy the stereo atom when the end
    has a heavier neighbour, so the bond is set up that way by hand.
    """
    mol = Chem.RWMol(Chem.MolFromSmiles("F/C=C(\\C)[*]"))
    dummy = chain._dummies(mol)[0]
    double = mol.GetBondBetweenAtoms(1, 2)
    double.SetStereoAtoms(0, dummy)
    double.SetStereo(Chem.BondStereo.STEREOTRANS)
    chain._keep_double_bonds(mol, dummy, None)
    mol.RemoveAtom(dummy)
    capped = mol.GetMol()
    Chem.SanitizeMol(capped)
    Chem.SetDoubleBondNeighborDirections(capped)
    Chem.AssignStereochemistry(capped, cleanIt=True, force=True)
    assert Chem.MolToSmiles(capped) == Chem.MolToSmiles(Chem.MolFromSmiles("F/C=C\\C"))


def test_syndiotactic_says_so_when_every_backbone_centre_is_written(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A request the written stereochemistry overrules is not silently dropped."""
    monomer, tail_cap = WRITTEN_STEREO["in-unit"]
    spec = ChainSpec(
        monomer_smiles=monomer,
        degree_of_polymerization=4,
        tacticity="syndiotactic",
        tail_cap=tail_cap,
    )
    with caplog.at_level(logging.WARNING, logger=chain.__name__):
        assert Chem.MolToSmiles(assemble_chain(spec)) == _zipped(spec, 4)
    assert "nothing to alternate" in caplog.text


@pytest.mark.parametrize(
    ("monomer", "tacticity", "templates"),
    [
        # Nothing for tacticity to set: one template, as there always was.
        (PE, "syndiotactic", 1),
        (WRITTEN_STEREO["tail-anchor"][0], "atactic", 1),
        (PS, "isotactic", 1),
        # Alternating units need a template interior of each configuration.
        (PS, "syndiotactic", 2),
    ],
)
def test_each_interior_configuration_gets_a_template_of_its_own(
    monomer: str,
    tacticity: str,
    templates: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = []
    build_template = chain._build_template

    def counted(spec: ChainSpec, choices: Any, seed: int, kept: Any) -> Any:
        built.append(tuple(choices))
        return build_template(spec, choices, seed, kept)

    monkeypatch.setattr(chain, "_build_template", counted)
    spec = ChainSpec(
        monomer_smiles=monomer, degree_of_polymerization=7, tacticity=tacticity
    )
    choices = chain._tacticity_choices(spec, 7)
    blocks = chain._unit_blocks(
        spec, chain._add_hydrogens(chain._assemble(spec, choices)), choices
    )
    assert len(blocks) == 7
    assert len(built) == templates


@pytest.mark.parametrize(
    ("monomer", "tail_cap", "tacticity", "units", "seed"),
    [
        # Interior units all took one template unit's configuration.
        (PS, None, "syndiotactic", 7, 3),
        # Spinning the next unit about the tail anchor swapped it with one of
        # the anchor's own substituents.
        (*WRITTEN_STEREO["tail-anchor"], "atactic", 7, 3),
        # Spinning it about a head-to-tail line that is not a bond pushed it
        # into the centre beside the anchor. Intermittent, so these seeds are
        # ones that fail without the fix.
        (PLA, "[*]O", "atactic", 7, 4),
        (*WRITTEN_STEREO["in-unit"], "atactic", 9, 4),
        # A ring anchor has no torsion to turn, and a unit this bulky grows
        # through the one behind it unless that is tested too.
        (*WRITTEN_STEREO["sugar-ketal"], "atactic", 7, 3),
    ],
)
def test_grown_conformers_are_the_stereoisomer_asked_for(
    monomer: str,
    tail_cap: str | None,
    tacticity: str,
    units: int,
    seed: int,
    tmp_path: Path,
) -> None:
    """The coordinates are what the simulation runs, whatever the tags say."""
    result = build_chain(
        ChainSpec(
            monomer_smiles=monomer,
            degree_of_polymerization=units,
            tacticity=tacticity,
            tail_cap=tail_cap,
            seed=seed,
        ),
        n_conformers=3,
        output_dir=tmp_path,
        embedder="grown",
    )
    _assert_built_as_recorded(result)


def _assert_built_as_recorded(result: ChainResult) -> None:
    """Every conformer's coordinates are the stereoisomer its SMILES records."""
    for path in result.sdf_paths:
        conformer = _conformer(path)
        Chem.AssignStereochemistryFrom3D(conformer)
        assert Chem.MolToSmiles(Chem.RemoveHs(conformer)) == result.smiles


@pytest.mark.parametrize(
    ("name", "units", "seed"),
    [
        # Spinning the next unit about a line that is not a bond twisted a
        # double bond close by, and the relaxation settled it the other way.
        # Intermittent, so these seeds are ones that fail without the fix.
        ("cis-polybutadiene", 5, 17),
        ("polyacetylene", 5, 1),
        ("fumarate", 5, 0),
        ("trisubstituted", 5, 3),
        # A tail anchor at one end of the bond: it has no torsion to turn.
        ("trans-ppv", 7, 3),
    ],
)
def test_grown_double_bonds_have_the_geometry_asked_for(
    name: str, units: int, seed: int, tmp_path: Path
) -> None:
    monomer, head_cap, tail_cap = {
        "cis-polybutadiene": ("[*]C/C=C\\C[*]", None, None),
        **WRITTEN_DOUBLE_BONDS,
    }[name]
    result = build_chain(
        ChainSpec(
            monomer_smiles=monomer,
            degree_of_polymerization=units,
            head_cap=head_cap,
            tail_cap=tail_cap,
            seed=seed,
        ),
        n_conformers=3,
        output_dir=tmp_path,
        embedder="grown",
    )
    _assert_built_as_recorded(result)


def test_a_twisted_double_bond_is_caught() -> None:
    """Trans coordinates on a cis chain are the other stereoisomer."""
    cis, trans = (
        chain._add_hydrogens(
            assemble_chain(
                ChainSpec(monomer_smiles=monomer, degree_of_polymerization=3)
            )
        )
        for monomer in ("[*]C/C=C\\C[*]", "[*]C/C=C/C[*]")
    )
    assert chain._embed_etkdg(trans, 1)
    assert chain._misbuilt_units(trans) == []
    chain._set_conformer(cis, chain._positions(trans))
    assert chain._misbuilt_units(cis) == [0, 1, 2]


def test_a_conformer_that_contradicts_its_tags_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mirror-image conformer is the other stereoisomer, so it is not written."""
    optimise = chain._optimise

    def mirrored(molecule: Chem.Mol, max_iters: int) -> None:
        optimise(molecule, max_iters)
        chain._set_conformer(molecule, chain._positions(molecule) * [-1.0, 1.0, 1.0])

    monkeypatch.setattr(chain, "_optimise", mirrored)
    with pytest.raises(ChainError, match="different stereoisomer"):
        build_chain(
            ChainSpec(monomer_smiles=PS, degree_of_polymerization=3),
            output_dir=tmp_path,
        )
    # Polyethylene has no configuration for a mirror to change.
    build_chain(
        ChainSpec(monomer_smiles=PE, degree_of_polymerization=3), output_dir=tmp_path
    )


def _mirror_embeddings(monkeypatch: pytest.MonkeyPatch, count: int) -> list[int]:
    """Mirror the first *count* ETKDG embeddings; return every seed embedded."""
    embed = chain._embed_etkdg
    seeds: list[int] = []

    def mirrored(molecule: Chem.Mol, seed: int, **options: Any) -> bool:
        embedded = embed(molecule, seed, **options)
        if len(seeds) < count:
            positions = chain._positions(molecule) * [-1.0, 1.0, 1.0]
            chain._set_conformer(molecule, positions)
        seeds.append(seed)
        return embedded

    monkeypatch.setattr(chain, "_embed_etkdg", mirrored)
    return seeds


def test_a_template_of_the_wrong_stereoisomer_is_embedded_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every unit stamped from it would be wrong, so only a new embedding helps."""
    seeds = _mirror_embeddings(monkeypatch, 1)
    spec = ChainSpec(
        monomer_smiles=PS, degree_of_polymerization=5, tacticity="isotactic"
    )
    result = build_chain(spec, output_dir=tmp_path, embedder="grown")
    _assert_built_as_recorded(result)
    # The first seed is the one a template that came out right always had.
    first = derive_seed(spec.seed, "template")
    assert seeds == [first, derive_seed(first, "retry", "1")]


def test_a_template_is_judged_on_the_units_the_chain_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeds = _mirror_embeddings(monkeypatch, 1 + chain._TEMPLATE_TRIES)
    spec = ChainSpec(monomer_smiles=PS, tacticity="isotactic")
    choices = chain._tacticity_choices(spec, 4)
    # A later template supplies one interior unit; this one supplies none.
    chain._build_template(spec, choices, 1, ())
    assert seeds == [1]
    with pytest.raises(ChainError, match="different stereoisomer"):
        chain._build_template(spec, choices, 1, range(4))
    assert len(seeds) == 1 + chain._TEMPLATE_TRIES


def test_atom_names_are_unique_and_fit_four_columns() -> None:
    """PDB atom names are truncated to four without complaint, so they must fit."""
    molecule = Chem.AddHs(
        assemble_chain(ChainSpec(monomer_smiles=PE, degree_of_polymerization=60))
    )
    names = _atom_names(molecule)
    assert len(set(names)) == len(names) == molecule.GetNumAtoms()
    assert max(len(name) for name in names) <= 4


def test_atom_names_stay_unique_when_two_elements_share_a_first_letter() -> None:
    """The 757th carbon counts to ``CL1``, which the first chlorine is too."""
    molecule = Chem.MolFromSmiles("CC(Cl)" * 400)
    names = _atom_names(molecule)
    assert len(set(names)) == molecule.GetNumAtoms()
    assert max(len(name) for name in names) <= 4
    symbols = [atom.GetSymbol().upper() for atom in molecule.GetAtoms()]
    assert all(map(str.startswith, names, symbols))
    # What a shorter chain was called is what it is still called.
    short = Chem.MolFromSmiles("CC(Cl)" * 378)
    assert names[: short.GetNumAtoms()] == _atom_names(short)


def test_the_file_stem_may_carry_a_path(tmp_path: Path) -> None:
    built = build_chain(
        replace(PE12, degree_of_polymerization=2), "melts/pe", output_dir=tmp_path
    )
    assert built.pdb_paths == (str(tmp_path / "melts" / "pe_0.pdb"),)
    assert Path(built.sdf_paths[0]).is_file()


def test_the_trans_fraction_inverts_the_characteristic_ratio() -> None:
    """The documented worked values; a stiffer chain wants more trans."""
    assert _trans_fraction(7.0) == pytest.approx(0.681, abs=0.002)
    assert _trans_fraction(4.31) == pytest.approx(0.550, abs=0.002)
    assert _trans_fraction(4.0) < _trans_fraction(7.0) < _trans_fraction(10.0)


def test_the_trans_fraction_stays_a_probability() -> None:
    """Absurd targets clamp rather than producing a probability outside [0, 1]."""
    assert 0.0 < _trans_fraction(1.0) < _trans_fraction(1000.0) < 1.0


def test_characteristic_ratio_of_a_straight_chain() -> None:
    """A rod of n bonds of length l has R^2 = (n l)^2, so C = n."""
    positions = np.array([[i * 0.15, 0.0, 0.0] for i in range(11)])
    assert _characteristic_ratio(positions, range(11), 0.15) == pytest.approx(10.0)


def test_a_chain_is_written_as_one_file_pair_per_conformer(pe12: ChainResult) -> None:
    """Packing needs the PDBs; parameterisation needs an SDF's bond orders."""
    assert len(pe12.sdf_paths) == len(pe12.pdb_paths) == 4
    assert all(Path(path).is_file() for path in (*pe12.sdf_paths, *pe12.pdb_paths))
    assert pe12.embedder == "grown"


def test_molar_mass_counts_the_explicit_hydrogens_once(pe12: ChainResult) -> None:
    """A twelve-unit polyethylene capped with hydrogen is C24H50."""
    assert pe12.molar_mass_g_mol == pytest.approx(338.66, abs=0.05)
    assert pe12.n_atoms == 74


def test_conformers_differ_from_one_another(pe12: ChainResult) -> None:
    """Packing one conformer N times makes a cell of N identical coils."""
    assert len(set(pe12.radius_of_gyration_nm)) == 4


def test_the_seed_decides_the_conformers(pe12: ChainResult, tmp_path: Path) -> None:
    """The same seed gives the same coordinates, and another seed other ones.

    Otherwise every run of a study would pack the same cell.
    """
    again = build_chain(PE12, "again", n_conformers=2, output_dir=tmp_path)
    other = build_chain(
        ChainSpec(monomer_smiles=PE, degree_of_polymerization=12, seed=6),
        "other",
        n_conformers=2,
        output_dir=tmp_path,
    )
    assert again.radius_of_gyration_nm == pe12.radius_of_gyration_nm[:2]
    assert other.radius_of_gyration_nm != again.radius_of_gyration_nm


def test_chain_result_floats_keep_the_recorded_build_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even one ulp changes the exact floats compared by build/inputs.json.

    Fix the coordinates, since RDKit embedding and optimisation can vary
    across environments even with the same seed. These synthetic conformers
    pin the original dimension arithmetic, including conversion to nm after
    measuring in angstrom: converting first changes the first radius by ulps.
    """
    indices = np.arange(74, dtype=np.float64)
    first = np.column_stack(
        (indices * 0.25, (indices % 3) * 0.5, (indices % 5) * 0.125)
    )
    second = np.column_stack(
        (indices * 0.125, (indices % 7) * 0.25, (indices % 3) * 0.5)
    )
    # Binary-exact inputs, with backbone endpoints separated on one axis to
    # avoid platform-dependent dot-product rounding in the characteristic ratio.
    first[23] = (10.0, 0.0, 0.0)
    second[23] = (0.0, 20.0, 0.0)
    conformers = iter((first, second))

    def embed(molecule: Chem.Mol, seed: int) -> bool:
        chain._set_conformer(molecule, next(conformers))
        return True

    monkeypatch.setattr(chain, "_embed_etkdg", embed)
    result = build_chain(
        PE12,
        "golden",
        n_conformers=2,
        output_dir=tmp_path,
        embedder="etkdg",
    )
    assert result.molar_mass_g_mol == 338.664
    assert result.radius_of_gyration_nm == (0.4073141443172232, 0.41367128630786976)
    assert result.max_extent_nm == (1.8396255526688414, 3.90870996683318)
    assert result.characteristic_ratio == 5.686168592683366


def test_chain_and_protocol_dimension_kernels_agree(pe12: ChainResult) -> None:
    """The two unit conventions agree, without rerouting recorded build floats."""
    molecule = _conformer(pe12.sdf_paths[0])
    masses = np.array(
        [molecule.GetAtomWithIdx(index).GetMass() for index in range(pe12.n_atoms)],
        dtype=np.float64,
    )
    rng = np.random.default_rng(40)
    conformers = [np.asarray(molecule.GetConformer().GetPositions(), dtype=np.float64)]
    conformers.extend(rng.normal(size=(pe12.n_atoms, 3)) for _ in range(200))
    for positions_angstrom in conformers:
        sums = _chain_dimension_sums(
            positions_angstrom / 10.0,
            pe12.backbone,
            pe12.n_atoms,
            1,
            masses=masses,
        )
        assert sums.sum_radius_of_gyration_nm == pytest.approx(
            _radius_of_gyration_nm(molecule, positions_angstrom), rel=0.0, abs=1e-12
        )
        assert sums.sum_bond_length_nm == pytest.approx(
            _mean_bond_length_nm(positions_angstrom, pe12.backbone), rel=0.0, abs=1e-12
        )


def test_the_backbone_runs_bonded_from_head_to_tail(pe12: ChainResult) -> None:
    """Nothing downstream can recover it: the caps consumed the attachment points."""
    molecule = _conformer(pe12.sdf_paths[0])
    assert len(set(pe12.backbone)) == len(pe12.backbone) == 24
    assert all(
        molecule.GetAtomWithIdx(index).GetSymbol() == "C" for index in pe12.backbone
    )
    assert all(
        molecule.GetBondBetweenAtoms(first, second) is not None
        for first, second in pairwise(pe12.backbone)
    )


def test_the_extent_bound_never_understates_the_real_extent(pe12: ChainResult) -> None:
    """packmol cannot place a conformer longer than the box."""
    positions = np.asarray(_conformer(pe12.sdf_paths[0]).GetConformer().GetPositions())
    deltas = (positions[:, None, :] - positions[None, :, :]) / 10.0
    real = float(np.sqrt((deltas**2).sum(axis=-1)).max())
    assert pe12.max_extent_nm[0] >= real - 1e-9


def test_short_chains_are_embedded_with_etkdg(tmp_path: Path) -> None:
    """The grown embedder needs four units to have a template to stamp."""
    spec = ChainSpec(monomer_smiles=PE, degree_of_polymerization=2)
    assert build_chain(spec, "short", output_dir=tmp_path).embedder == "etkdg"
    with pytest.raises(ChainError, match="at least 4 units"):
        build_chain(spec, "grown", output_dir=tmp_path, embedder="grown")


def test_the_pdb_is_one_residue_and_matches_the_sdf(tmp_path: Path) -> None:
    """The topology comes from the PDB and the parameters from the SDF.

    They have to describe the same atoms in the same order, or the System ends
    up with every parameter on the wrong atom and nothing raises.
    """
    from openmm import app

    result = build_chain(
        ChainSpec(monomer_smiles=PS, degree_of_polymerization=4, residue_name="PS"),
        "chain",
        output_dir=tmp_path,
    )
    pdb = app.PDBFile(result.pdb_paths[0])
    sdf = _conformer(result.sdf_paths[0])

    assert pdb.topology.getNumResidues() == 1
    assert next(pdb.topology.residues()).name == "PS"
    assert pdb.topology.getNumAtoms() == sdf.GetNumAtoms() == result.n_atoms
    assert sum(1 for _ in pdb.topology.bonds()) == sdf.GetNumBonds()
    assert [atom.element.symbol for atom in pdb.topology.atoms()] == [
        atom.GetSymbol() for atom in sdf.GetAtoms()
    ]


def test_the_grown_embedder_reproduces_the_expected_chain_dimensions(
    tmp_path: Path,
) -> None:
    """The point of sampling torsions rather than tabulating them.

    A single chain's end-to-end distance has the scatter of a random walk, so
    this averages over a sample.
    """
    result = build_chain(
        ChainSpec(monomer_smiles=PE, degree_of_polymerization=40, residue_name="PE"),
        "chain",
        n_conformers=24,
        output_dir=tmp_path,
    )
    assert result.characteristic_ratio == pytest.approx(7.0, rel=0.35)

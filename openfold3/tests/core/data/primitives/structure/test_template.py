# Copyright 2026 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
import gzip
import shutil
from pathlib import Path

import numpy as np
import pytest
from biotite.structure import AtomArray
from biotite.structure.io import pdbx

import openfold3
from openfold3.core.data.io.structure.cif import _load_ciffile, parse_mmcif
from openfold3.core.data.pipelines.sample_processing.template import (
    process_template_structures_of3,
)
from openfold3.core.data.primitives.structure.component import BiotiteCCDWrapper
from openfold3.core.data.primitives.structure.metadata import (
    get_asym_id_to_canonical_seq_dict,
)
from openfold3.core.data.primitives.structure.template import (
    TemplateSlice,
    build_direct_template_slices,
    parse_template_structure,
    sample_templates,
)
from openfold3.core.data.primitives.structure.tokenization import tokenize_atom_array
from openfold3.tests.utils.template_helpers import (
    TEMPLATE_ID,
    make_cache_entry,
    template_structure_array_path,
    write_cache_npz,
)

MMCIFS_DIR = Path(openfold3.__file__).parent / "tests" / "test_data" / "mmcifs"
# 2q2k chains B and C are identical 70-residue proteins
TEMPLATE_CIF = MMCIFS_DIR / "2q2k.cif"


def _cache_entry():
    """The single template both written to the cache and expected back out."""
    return make_cache_entry([[1, 1], [2, 2]])


def _write_cache_npz(path: Path) -> Path:
    return write_cache_npz(path, {TEMPLATE_ID: _cache_entry()})


def _assembly_data(cache_npz: Path) -> dict:
    return {
        "A": {
            "template_ids": [TEMPLATE_ID],
            "cache_entry_file_path": cache_npz,
        }
    }


def _cache_none(tmp_path: Path) -> None:
    return None


def _cache_tmp_path(tmp_path: Path) -> Path:
    return tmp_path


def _structure_arrays_none(tmp_path: Path) -> None:
    """No preparsed structure arrays -> the existence filter is skipped."""
    return None


def _structure_arrays_dummy(tmp_path: Path) -> Path:
    """A dummy structure erray (empty inside)"""
    array_dir = tmp_path / "arrays"
    struct_path = template_structure_array_path(array_dir)
    struct_path.parent.mkdir(parents=True, exist_ok=True)
    struct_path.touch()
    return array_dir


@pytest.mark.parametrize(
    "make_cache_directory, make_structure_array_directory, expected",
    [
        pytest.param(
            _cache_none, _structure_arrays_none, {}, id="no_cache__no_arrays__drops"
        ),
        pytest.param(
            _cache_none, _structure_arrays_dummy, {}, id="no_cache__with_arrays__drops"
        ),
        pytest.param(
            _cache_tmp_path,
            _structure_arrays_none,
            {TEMPLATE_ID: _cache_entry()},
            id="cache__no_arrays__loads",
        ),
        pytest.param(
            _cache_tmp_path,
            _structure_arrays_dummy,
            {TEMPLATE_ID: _cache_entry()},
            id="cache__with_arrays__loads",
        ),
    ],
)
def test_sample_templates_cache_directory_gate(
    tmp_path, make_cache_directory, make_structure_array_directory, expected
):
    cache_npz = _write_cache_npz(tmp_path / "chainA.npz")

    actual = sample_templates(
        assembly_data=_assembly_data(cache_npz),
        template_cache_directory=make_cache_directory(tmp_path),
        n_templates=4,
        take_top_k=True,  # deterministic: k = min(len(ids), n_templates)
        chain_id="A",
        template_structure_array_directory=make_structure_array_directory(tmp_path),
        template_file_format="npz",
    )

    np.testing.assert_equal(
        {k: dataclasses.asdict(v) for k, v in actual.items()},
        {k: dataclasses.asdict(v) for k, v in expected.items()},
    )


def test_template_id_with_underscores_is_parsed(tmp_path):
    """Entry IDs may contain underscores, so template IDs split on the last one."""
    structure_dir = tmp_path / "structures"
    structure_dir.mkdir()
    shutil.copy(MMCIFS_DIR / "1ubq.cif", structure_dir / "my_model_1.cif")

    parsed = parse_template_structure(
        template_structures_directory=structure_dir,
        template_structure_array_directory=None,
        template_pdb_chain_id="my_model_1_A",
        template_file_format="cif",
        ccd=BiotiteCCDWrapper(),
    )

    assert parsed is not None and parsed.array_length() > 0


# ---------------------------------------------------------------------------
# CIF-direct templates: built from the pinned file at featurization
# ---------------------------------------------------------------------------


def _query_chain(chain_id: str = "B") -> AtomArray:
    atom_array = parse_mmcif(TEMPLATE_CIF).atom_array
    chain = atom_array[atom_array.label_asym_id == chain_id]
    tokenize_atom_array(chain)
    return chain


def _query_sequence(chain_id: str = "B") -> str:
    return get_asym_id_to_canonical_seq_dict(_load_ciffile(TEMPLATE_CIF))[chain_id]


def _build(
    cif_paths,
    cif_chain_ids=None,
    n_templates=4,
    min_score=0.1,
):
    return build_direct_template_slices(
        cif_paths=cif_paths,
        cif_chain_ids=cif_chain_ids,
        query_sequence=_query_sequence(),
        atom_array_query_chain=_query_chain(),
        n_templates=n_templates,
        min_score=min_score,
        ccd=BiotiteCCDWrapper(),
    )


def _coords(slices: list[TemplateSlice]) -> np.ndarray:
    return np.concatenate([s.atom_array.coord for s in slices])


def _shifted_copy(destination: Path, shift: float) -> Path:
    cif = pdbx.CIFFile.read(str(TEMPLATE_CIF))
    atom_site = cif.block["atom_site"]
    for axis in ("Cartn_x", "Cartn_y", "Cartn_z"):
        atom_site[axis] = pdbx.CIFColumn(atom_site[axis].as_array(float) + shift)
    cif.write(str(destination))
    return destination


@pytest.mark.parametrize("filename", ["2q2k.cif", "my_model_1.cif", "model.cif.gz"])
def test_direct_template_any_filename(tmp_path, filename):
    """A pinned file is used whatever its name: PDB ID, underscores or gzip."""
    pinned = tmp_path / filename
    if filename.endswith(".gz"):
        with TEMPLATE_CIF.open("rb") as src, gzip.open(pinned, "wb") as dst:
            shutil.copyfileobj(src, dst)
    else:
        shutil.copy(TEMPLATE_CIF, pinned)

    slices = _build([pinned])

    assert len(slices) == 1
    np.testing.assert_array_equal(_coords(slices), _coords(_build([TEMPLATE_CIF])))


def test_direct_template_edits_take_effect(tmp_path):
    """Editing a pinned file changes the template: nothing is cached across calls."""
    pinned = shutil.copy(TEMPLATE_CIF, tmp_path / "2q2k.cif")
    before = _coords(_build([pinned]))

    _shifted_copy(pinned, shift=10.0)
    after = _coords(_build([pinned]))

    np.testing.assert_allclose(after, before + 10.0, atol=1e-3)


def test_direct_template_ignores_same_name_decoys(tmp_path):
    """Structure directories and arrays named like the pinned file are never read."""
    pinned = shutil.copy(TEMPLATE_CIF, tmp_path / "2q2k.cif")
    decoy_dir = tmp_path / "structures"
    decoy_dir.mkdir()
    _shifted_copy(decoy_dir / "2q2k.cif", shift=50.0)
    query_chain = _query_chain()

    collection = process_template_structures_of3(
        atom_array=query_chain,
        n_templates=4,
        take_top_k=True,
        min_n_tokens_per_chain=5,
        template_cache_directory=None,
        assembly_data={
            chain_id: {
                "template_cif_paths": [pinned],
                "template_cif_chain_ids": None,
                "query_sequence": _query_sequence(),
            }
            for chain_id in np.unique(query_chain.chain_id)
        },
        template_structures_directory=decoy_dir,
        template_structure_array_directory=tmp_path / "arrays",
        template_file_format="cif",
        ccd=BiotiteCCDWrapper(),
    )

    (slices,) = collection.template_slices.values()
    np.testing.assert_array_equal(_coords(slices), _coords(_build([TEMPLATE_CIF])))


def test_direct_template_without_directories(tmp_path):
    """Direct templates need no structure directory or array directory."""
    query_chain = _query_chain()

    collection = process_template_structures_of3(
        atom_array=query_chain,
        n_templates=4,
        take_top_k=True,
        min_n_tokens_per_chain=5,
        template_cache_directory=None,
        assembly_data={
            chain_id: {
                "template_cif_paths": [TEMPLATE_CIF],
                "template_cif_chain_ids": None,
                "query_sequence": _query_sequence(),
            }
            for chain_id in np.unique(query_chain.chain_id)
        },
        template_structures_directory=None,
        template_structure_array_directory=None,
        template_file_format="cif",
        ccd=BiotiteCCDWrapper(),
    )

    assert [len(s) for s in collection.template_slices.values()] == [1]


def test_direct_template_missing_file_warns_and_continues(tmp_path, caplog):
    missing = tmp_path / "missing.cif"

    slices = _build([missing, TEMPLATE_CIF])

    assert len(slices) == 1
    assert str(missing) in caplog.text


def test_direct_template_unparseable_file_warns_and_continues(tmp_path, caplog):
    broken = tmp_path / "broken.cif"
    broken.write_text("not a cif")

    slices = _build([broken, TEMPLATE_CIF])

    assert len(slices) == 1
    assert str(broken) in caplog.text


def test_direct_template_logs_at_info_level(caplog):
    slices = _build([TEMPLATE_CIF])

    assert len(slices) == 1
    assert "CIF Direct: Using direct template CIF" in caplog.text
    assert "CIF Direct: Direct template selection" in caplog.text


def test_direct_template_specified_chain_is_used():
    slices = _build([TEMPLATE_CIF], cif_chain_ids=["C"])

    (template_slice,) = slices
    assert set(template_slice.atom_array.label_asym_id) == {"C"}


def test_direct_template_n_templates_cap(tmp_path):
    copy = shutil.copy(TEMPLATE_CIF, tmp_path / "copy.cif")

    assert len(_build([TEMPLATE_CIF, copy], n_templates=1)) == 1
    assert len(_build([TEMPLATE_CIF, copy], n_templates=2)) == 2


def test_direct_template_below_min_score_is_dropped():
    assert _build([TEMPLATE_CIF], min_score=1.01) == []

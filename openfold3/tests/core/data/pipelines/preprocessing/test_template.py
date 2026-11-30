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

"""Tests for the shared and inference halves of the TemplatePreprocessor pipeline.

Train-mode tests live in test_template_train.py.
"""

import getpass
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pytest

import openfold3
from openfold3.core.data.io.sequence.template import TemplateData
from openfold3.core.data.io.structure.cif import _load_ciffile
from openfold3.core.data.pipelines.preprocessing import template as template_module
from openfold3.core.data.pipelines.preprocessing.template import (
    TemplatePrecachePreprocessor,
    TemplatePreprocessor,
    TemplatePreprocessorInputInference,
    TemplatePreprocessorSettings,
    TemplateStructurePreprocessor,
    build_template_cache_key,
    collate_data_logs,
    data_log_to_tsv,
    fails_template_release_date_checks,
    fails_template_sequence_checks,
    match_template_seq_from_aln_to_struc,
    remap_template_chain_id,
)
from openfold3.core.data.primitives.sequence.hash import get_sequence_hash
from openfold3.core.data.primitives.structure.metadata import (
    get_asym_id_to_canonical_seq_dict,
)
from openfold3.core.data.primitives.structure.template_paths import TemplateEntry
from openfold3.core.data.resources.residues import MoleculeType
from openfold3.projects.of3_all_atom.config.inference_query_format import (
    Chain,
    InferenceQuerySet,
    Query,
)


@pytest.mark.parametrize(
    ("filename", "entry_id", "normalized_filename"),
    [
        ("3juh.cif", "3juh", "3juh.cif"),
        ("3mb6.cif.gz", "3mb6", "3mb6.cif.gz"),
    ],
)
def test_template_entry_from_cif_path(filename, entry_id, normalized_filename):
    result = TemplateEntry.from_cif_path(Path(filename))
    assert result == TemplateEntry(entry_id=entry_id, path=Path(normalized_filename))
    assert result.filename == normalized_filename


def test_cif_entry_is_immutable():
    entry = TemplateEntry(entry_id="3mb6", path=Path("3mb6.cif.gz"))
    with pytest.raises(AttributeError):
        entry.entry_id = "other"


def test_template_entry_from_cif_path_rejects_unsupported_suffix():
    with pytest.raises(ValueError, match="must end in '.cif' or '.cif.gz'"):
        TemplateEntry.from_cif_path(Path("3mb6.pdb"))


def _make_template(
    *,
    entry_id: str = "1abc",
    chain_id: str = "A",
    seq: str = "ACDEFGHIK",
    seq_id: float = 0.5,
    q_cov: float | None = 0.5,
) -> TemplateData:
    """Minimal TemplateData for the pure-logic checks (only a few fields are read)."""
    return TemplateData(
        index=0,
        entry_id=entry_id,
        chain_id=chain_id,
        query_aln_pos=None,
        aln_pos=None,
        seq_id=seq_id,
        q_cov=q_cov,
        seq=seq,
    )


# ---------------------------------------------------------------------------
# Tier A: pure logic functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "template, max_seq_id, min_align, min_len, expected",
    [
        pytest.param(
            _make_template(), None, None, None, False, id="all_thresholds_none_passes"
        ),
        pytest.param(
            _make_template(seq_id=0.9),
            0.8,
            None,
            None,
            True,
            id="seq_id_over_max_fails",
        ),
        pytest.param(
            _make_template(seq_id=0.8),
            0.8,
            None,
            None,
            False,
            id="seq_id_equals_max_passes",
        ),
        pytest.param(
            _make_template(q_cov=0.4),
            None,
            0.5,
            None,
            True,
            id="q_cov_below_min_align_fails",
        ),
        pytest.param(
            _make_template(q_cov=0.5),
            None,
            0.5,
            None,
            False,
            id="q_cov_equals_min_align_passes",
        ),
        pytest.param(
            _make_template(seq="ACD"),
            None,
            None,
            5,
            True,
            id="seq_shorter_than_min_len_fails",
        ),
        pytest.param(
            _make_template(seq="ACDEF"),
            None,
            None,
            5,
            False,
            id="seq_equals_min_len_passes",
        ),
        pytest.param(
            _make_template(seq_id=0.9, q_cov=0.4, seq="ACD"),
            0.8,
            0.5,
            5,
            True,
            id="multiple_thresholds_tripped_fails",
        ),
    ],
)
def test_fails_template_sequence_checks(
    template, max_seq_id, min_align, min_len, expected
):
    assert (
        fails_template_sequence_checks(template, max_seq_id, min_align, min_len)
        is expected
    )


_T_2020 = datetime(2020, 1, 1)
_T_2021 = datetime(2021, 1, 1)


@pytest.mark.parametrize(
    "template_date, query_date, max_date, min_diff, expected",
    [
        pytest.param(_T_2020, None, None, None, False, id="no_constraints_passes"),
        pytest.param(_T_2021, None, _T_2020, None, True, id="template_after_max_fails"),
        pytest.param(
            _T_2020, None, _T_2021, None, False, id="template_before_max_passes"
        ),
        pytest.param(
            _T_2020, None, _T_2020, None, True, id="template_equals_max_fails"
        ),
        pytest.param(
            _T_2020,
            datetime(2020, 1, 11),
            None,
            10,
            False,
            id="diff_equals_min_passes",
        ),
        pytest.param(
            _T_2020,
            datetime(2020, 1, 6),
            None,
            10,
            True,
            id="diff_below_min_fails",
        ),
    ],
)
def test_fails_template_release_date_checks(
    template_date, query_date, max_date, min_diff, expected
):
    assert (
        fails_template_release_date_checks(
            template_release_date=template_date,
            query_release_date=query_date,
            max_template_release_date=max_date,
            min_release_date_diff=min_diff,
        )
        is expected
    )


def test_fails_template_release_date_checks_requires_query_date():
    """min_release_date_diff without a query release date is a programming error."""
    with pytest.raises(ValueError, match="Query release date not provided"):
        fails_template_release_date_checks(
            template_release_date=_T_2020,
            query_release_date=None,
            max_template_release_date=None,
            min_release_date_diff=10,
        )


@pytest.mark.parametrize(
    "original_chain_id, seq_from_aln, chain_id_seq_map, expected",
    [
        pytest.param(
            "A",
            "DEF",
            {"A": "DEF", "B": "DEFGHI"},
            "B",
            id="seq_found_in_other_chain",
        ),
        pytest.param(
            "A",
            "DEF",
            {"A": "DEF"},
            None,
            id="only_original_chain_matches_returns_none",
        ),
        pytest.param(
            "A",
            "WYV",
            {"A": "DEF", "B": "GHI"},
            None,
            id="no_chain_matches_returns_none",
        ),
        pytest.param(
            "A",
            "GH",
            {"A": "DEF", "B": "FGHIK"},
            "B",
            id="subsequence_match",
        ),
    ],
)
def test_remap_template_chain_id(
    original_chain_id, seq_from_aln, chain_id_seq_map, expected
):
    assert (
        remap_template_chain_id(original_chain_id, seq_from_aln, chain_id_seq_map)
        == expected
    )


@pytest.mark.parametrize(
    "chain_id, seq, chain_id_seq_map, expected",
    [
        pytest.param(
            "C",
            "DEF",
            {"A": "XYZ", "B": "DEFGHI"},
            "B",
            id="branch_A_chain_absent_remaps",
        ),
        pytest.param(
            "A",
            "GHI",
            {"A": "DEF", "B": "GHIKL"},
            "B",
            id="branch_B_chain_present_seq_mismatch_remaps",
        ),
        pytest.param(
            "A",
            "DEF",
            {"A": "DEFGHI", "B": "XYZ"},
            "A",
            id="branch_C_chain_present_seq_matches_keeps_original",
        ),
        pytest.param(
            "C",
            "WYV",
            {"A": "DEF", "B": "GHI"},
            None,
            id="absent_chain_no_remap_returns_none",
        ),
    ],
)
def test_match_template_seq_from_aln_to_struc(
    chain_id, seq, chain_id_seq_map, expected
):
    template = _make_template(chain_id=chain_id, seq=seq)
    assert match_template_seq_from_aln_to_struc(template, chain_id_seq_map) == expected


def _visible_content_hash(*parts) -> str:
    """Stand-in for `get_file_content_hash` that echoes what it was handed.

    Keeps these tests free of file IO and, more usefully, makes the argument order
    `build_template_cache_key` builds up visible in the asserted key.
    """
    return "|".join(
        "None" if part is None else part.name if isinstance(part, Path) else str(part)
        for part in parts
    )


_SEQ = "ACDEF"
_SEQ_PART = f"seq-{get_sequence_hash(_SEQ)}"

# Applied per test so no file is ever opened; the stub's echo shows, in the asserted
# key, exactly which parts `build_template_cache_key` hands to the content hasher.
_no_file_io = patch.object(
    template_module, "get_file_content_hash", _visible_content_hash
)


@_no_file_io
def test_build_template_cache_key_shape():
    """`seq-<hash of the sequence>.aln-<hash of the alignment>`."""
    key = build_template_cache_key(
        sequence=_SEQ, aln_path=Path("/msas/rep0/colabfold_template.m8")
    )

    assert key == f"{_SEQ_PART}.aln-colabfold_template.m8"


@_no_file_io
def test_build_template_cache_key_separates_sources_for_one_sequence():
    """The regression this key exists for (issue #294 follow-up).

    Queries sharing a sequence but declaring different alignments must not share a
    cache entry, while the shared `seq-` half stays visible so a directory listing
    still shows they are the same sequence.
    """
    keys = [
        build_template_cache_key(sequence=_SEQ, aln_path=Path("/msas/cf.m8")),
        build_template_cache_key(sequence=_SEQ, aln_path=Path("/msas/custom.a3m")),
    ]

    assert all(key.startswith(f"{_SEQ_PART}.") for key in keys)
    assert len(set(keys)) == 2

    # ...and the same alignment under a different sequence is a different entry too.
    other_sequence = build_template_cache_key(
        sequence="GHIKL", aln_path=Path("/msas/cf.m8")
    )
    assert not other_sequence.startswith(f"{_SEQ_PART}.")


# ---------------------------------------------------------------------------
# Tier B: pydantic validators
# ---------------------------------------------------------------------------


def test_input_inference_alignment_only_valid():
    inp = TemplatePreprocessorInputInference(
        aln_path=Path("/some/aln.sto"), query_seq_str="ACDEF"
    )
    assert inp.aln_path == Path("/some/aln.sto")


def test_input_inference_requires_alignment():
    with pytest.raises(ValueError, match="aln_path"):
        TemplatePreprocessorInputInference(query_seq_str="ACDEF")


def test_settings_rejects_unsupported_structure_format(tmp_path):
    with pytest.raises(NotImplementedError, match="structure_file_format"):
        TemplatePreprocessorSettings(
            output_directory=tmp_path, structure_file_format="pdb"
        )


def test_settings_rejects_min_release_date_diff_in_predict_mode(tmp_path):
    """Predict mode has no query release date to measure the difference from."""
    with pytest.raises(ValueError, match="min_release_date_diff"):
        TemplatePreprocessorSettings(
            mode="predict", output_directory=tmp_path, min_release_date_diff=60
        )

    # Train mode applies it per structure, against each structure's release date
    settings = TemplatePreprocessorSettings(
        mode="train", output_directory=tmp_path, min_release_date_diff=60
    )
    assert settings.min_release_date_diff == 60


def test_settings_derives_default_directories(tmp_path):
    with patch(
        "openfold3.core.data.tools.utils.tempfile.gettempdir",
        return_value=str(tmp_path),
    ):
        settings = TemplatePreprocessorSettings()

    output_directory = tmp_path / f"of3-of-{getpass.getuser()}" / "template_data"

    assert settings.output_directory == output_directory
    assert settings.structure_directory == output_directory / "template_structures"
    assert settings.cache_directory == output_directory / "template_cache"
    # Conditional directories stay None when their feature flag is off.
    assert settings.precache_directory is None
    assert settings.structure_array_directory is None
    assert settings.log_directory is None
    assert not output_directory.exists()


def test_template_directories_are_created_when_preprocessing_starts(tmp_path):
    output_directory = tmp_path / "template_data"
    structure_directory = tmp_path / "template_structures"
    structure_directory.mkdir()
    shutil.copy(MMCIFS_DIR / TEMPLATE_CIF, structure_directory / TEMPLATE_CIF)
    settings = TemplatePreprocessorSettings(
        output_directory=output_directory,
        structure_directory=structure_directory,
        fetch_missing_structures=False,
        create_precache=True,
        preparse_structures=True,
        create_logs=True,
        n_processes=1,
        worker_pool="thread",
    )

    assert settings.precache_directory == output_directory / "template_precache"
    assert (
        settings.structure_array_directory
        == output_directory / "template_structure_arrays"
    )
    assert settings.log_directory == output_directory / "template_logs"
    assert not output_directory.exists()

    query_set = _two_source_query_set(tmp_path, ["q_custom"])
    TemplatePreprocessor(input_set=query_set, config=settings)()

    assert settings.structure_directory.is_dir()
    assert settings.cache_directory.is_dir()
    assert settings.precache_directory.is_dir()
    assert settings.structure_array_directory.is_dir()
    assert settings.log_directory.is_dir()


def test_direct_only_query_does_not_create_preprocessing_directories(tmp_path, caplog):
    cif_path = _write_file(tmp_path / "direct.cif", "data_")
    query = Query(
        chains=[
            Chain(
                molecule_type="protein",
                chain_ids=["A"],
                sequence="ACDEF",
                template_cif_paths=[cif_path],
            )
        ]
    )
    output_directory = tmp_path / "template_data"
    settings = TemplatePreprocessorSettings(
        output_directory=output_directory,
        create_precache=True,
        create_logs=True,
    )

    TemplatePreprocessor(
        input_set=InferenceQuerySet(queries={"q0": query}), config=settings
    )()

    assert "Pinned CIF templates" in caplog.text
    assert "handled during featurization" in caplog.text
    assert not output_directory.exists()
    assert not settings.precache_directory.exists()
    assert not settings.log_directory.exists()


def test_inference_replaces_only_implicit_template_paths(tmp_path):
    explicit_cache = tmp_path / "my_cache"
    settings = TemplatePreprocessorSettings(cache_directory=explicit_cache)
    output_directory = tmp_path / "output" / "template_data"

    settings._set_inference_output_directory(output_directory)

    assert settings.output_directory == output_directory
    assert settings.structure_directory == output_directory / "template_structures"
    assert settings.cache_directory == explicit_cache
    assert not explicit_cache.exists()
    assert not output_directory.exists()


@pytest.mark.parametrize(
    "preprocessor_cls,output_field",
    [
        pytest.param(
            TemplatePrecachePreprocessor,
            "precache_directory",
            id="precache",
        ),
        pytest.param(
            TemplateStructurePreprocessor,
            "structure_array_directory",
            id="structure-arrays",
        ),
    ],
)
def test_standalone_template_consumers_create_output_when_called(
    tmp_path, preprocessor_cls, output_field
):
    structure_directory = tmp_path / "structures"
    structure_directory.mkdir()
    (structure_directory / "1abc.cif").write_text("data_1abc\n")
    system_tmp = tmp_path / "tmp"
    with patch(
        "openfold3.core.data.tools.utils.tempfile.gettempdir",
        return_value=str(system_tmp),
    ):
        if output_field == "precache_directory":
            settings = TemplatePreprocessorSettings(
                structure_directory=structure_directory,
                create_precache=True,
                worker_pool="thread",
            )
        else:
            settings = TemplatePreprocessorSettings(
                structure_directory=structure_directory,
                preparse_structures=True,
                worker_pool="thread",
            )
    output_directory = getattr(settings, output_field)
    preprocessor = preprocessor_cls(settings)

    assert output_directory is not None
    assert not output_directory.exists()

    # The placeholder structure fails to preprocess, which workers report and skip
    preprocessor()

    assert output_directory.is_dir()


@pytest.mark.parametrize(
    "preprocessor_cls,preprocessor_flag",
    [
        pytest.param(TemplatePrecachePreprocessor, "create_precache", id="precache"),
        pytest.param(
            TemplateStructurePreprocessor, "preparse_structures", id="structure-arrays"
        ),
    ],
)
def test_standalone_template_consumers_keep_compressed_source_path(
    tmp_path, preprocessor_cls, preprocessor_flag
):
    structure_directory = tmp_path / "structures"
    structure_directory.mkdir()
    structure_path = structure_directory / "model_rank_2.cif.gz"
    structure_path.touch()
    system_tmp = tmp_path / "tmp"

    with patch(
        "openfold3.core.data.tools.utils.tempfile.gettempdir",
        return_value=str(system_tmp),
    ):
        settings = TemplatePreprocessorSettings(
            structure_directory=structure_directory,
            structure_file_format="cif.gz",
            worker_pool="thread",
            **{preprocessor_flag: True},
        )

    preprocessor = preprocessor_cls(settings)

    assert preprocessor.template_entry_ids == ["model_rank_2"]
    assert preprocessor.template_entries == [
        TemplateEntry(entry_id="model_rank_2", path=structure_path)
    ]


# ---------------------------------------------------------------------------
# Tier C: bare-instance methods (no __init__, no mp.Pool)
# ---------------------------------------------------------------------------


def _make_bare_preprocessor(**attrs) -> TemplatePreprocessor:
    """Build a TemplatePreprocessor without running __init__ (no mp.Pool / file IO).

    Mirrors the pattern in test_template_parsers.py; only the attributes the method
    under test reads need to be set.
    """
    pre = object.__new__(TemplatePreprocessor)
    for key, value in attrs.items():
        setattr(pre, key, value)
    return pre


def _write_file(path: Path, content: str = "") -> Path:
    path.write_text(content)
    return path


def test_parse_inference_query_set_alignment_mode_dedup(tmp_path):
    """Two chains sharing an alignment path collapse to one input; moltype-mismatched
    chains are skipped."""
    aln = _write_file(tmp_path / "aln.sto", ">q\nACDEF\n")
    query = Query(
        chains=[
            Chain(
                molecule_type="protein",
                chain_ids=["A"],
                sequence="ACDEF",
                template_alignment_file_path=aln,
                template_entry_chain_ids=["1abc_A"],
            ),
            # Same alignment path -> deduplicated.
            Chain(
                molecule_type="protein",
                chain_ids=["B"],
                sequence="ACDEF",
                template_alignment_file_path=aln,
            ),
            # Non-protein -> skipped before template fields are read.
            Chain(
                molecule_type="dna",
                chain_ids=["C"],
                sequence="ACGT",
                template_alignment_file_path=aln,
            ),
        ]
    )
    iqs = InferenceQuerySet(queries={"q0": query})
    pre = _make_bare_preprocessor(input_set=iqs, moltypes=[MoleculeType.PROTEIN])

    pre._parse_inference_query_set()

    assert len(pre.inputs) == 1
    (template_input,) = pre.inputs.values()
    assert template_input.aln_path == Path(aln)
    assert template_input.query_seq_str == "ACDEF"
    assert template_input.template_entry_chain_ids == ["1abc_A"]
    # The mapping is keyed by cache key, which is what makes it the dedup bookkeeping.
    assert set(pre.inputs) == {template_input.cache_key}


def test_parse_inference_query_set_skips_cif_direct_chains(tmp_path):
    """CIF-direct chains are built at featurization and never preprocessed."""
    cif1 = _write_file(tmp_path / "t1.cif", "data_")
    cif2 = _write_file(tmp_path / "t2.cif", "data_")
    query = Query(
        chains=[
            Chain(
                molecule_type="protein",
                chain_ids=["A"],
                sequence="ACDEF",
                template_cif_paths=[cif1, cif2],
                template_cif_chain_ids=["A", "B"],
            ),
        ]
    )
    iqs = InferenceQuerySet(queries={"q0": query})
    pre = _make_bare_preprocessor(input_set=iqs, moltypes=[MoleculeType.PROTEIN])

    pre._parse_inference_query_set()

    assert pre.inputs == {}


def test_parse_inference_query_set_no_template_data_skipped(tmp_path):
    """A chain with neither alignment nor CIF produces no input."""
    query = Query(
        chains=[
            Chain(molecule_type="protein", chain_ids=["A"], sequence="ACDEF"),
        ]
    )
    iqs = InferenceQuerySet(queries={"q0": query})
    pre = _make_bare_preprocessor(input_set=iqs, moltypes=[MoleculeType.PROTEIN])

    pre._parse_inference_query_set()

    assert pre.inputs == {}


def test_update_inference_query_set(tmp_path):
    """Chains with a cache entry get the npz path + template ids; missing ones get
    None."""
    seq_present = "ACDEFGHIK"
    seq_missing = "KLMNPQRST"
    aln_present = _write_file(tmp_path / "present.sto")
    aln_missing = _write_file(tmp_path / "missing.sto")
    key_present = build_template_cache_key(sequence=seq_present, aln_path=aln_present)
    # Create the cache entry only for the present sequence.
    _write_file(tmp_path / f"{key_present}.npz")

    query = Query(
        chains=[
            Chain(
                molecule_type="protein",
                chain_ids=["A"],
                sequence=seq_present,
                template_alignment_file_path=aln_present,
            ),
            Chain(
                molecule_type="protein",
                chain_ids=["B"],
                sequence=seq_missing,
                template_alignment_file_path=aln_missing,
            ),
        ]
    )
    iqs = InferenceQuerySet(queries={"q0": query})
    pre = _make_bare_preprocessor(
        input_set=iqs,
        moltypes=[MoleculeType.PROTEIN],
        cache_directory=tmp_path,
        template_ids_by_cache_key={key_present: ["1abc_A", "2def_B"]},
    )

    pre._update_inference_query_set()

    chains = pre.input_set.queries["q0"].chains
    assert chains[0].template_alignment_file_path == tmp_path / f"{key_present}.npz"
    assert chains[0].template_entry_chain_ids == ["1abc_A", "2def_B"]
    assert chains[1].template_alignment_file_path is None
    assert chains[1].template_entry_chain_ids == []


def test_update_inference_query_set_skips_chains_without_template_input(tmp_path):
    """Chains without an alignment, incl. CIF-direct ones, must not inherit another
    query's cache entry just because they share a sequence."""
    seq = "ACDEFGHIK"
    aln_path = _write_file(tmp_path / "aln.m8")
    cif_path = _write_file(tmp_path / "1abc.cif")
    key = build_template_cache_key(sequence=seq, aln_path=aln_path)
    _write_file(tmp_path / f"{key}.npz")

    iqs = InferenceQuerySet(
        queries={
            "with_templates": Query(
                chains=[
                    Chain(
                        molecule_type="protein",
                        chain_ids=["A"],
                        sequence=seq,
                        template_alignment_file_path=aln_path,
                    )
                ]
            ),
            "cif_direct": Query(
                chains=[
                    Chain(
                        molecule_type="protein",
                        chain_ids=["A"],
                        sequence=seq,
                        template_cif_paths=[cif_path],
                    )
                ]
            ),
            "without_templates": Query(
                chains=[Chain(molecule_type="protein", chain_ids=["A"], sequence=seq)]
            ),
        }
    )
    pre = _make_bare_preprocessor(
        input_set=iqs,
        moltypes=[MoleculeType.PROTEIN],
        cache_directory=tmp_path,
        template_ids_by_cache_key={key: ["1abc_A"]},
    )

    pre._update_inference_query_set()

    with_templates = pre.input_set.queries["with_templates"].chains[0]
    assert with_templates.template_alignment_file_path == tmp_path / f"{key}.npz"
    assert with_templates.template_entry_chain_ids == ["1abc_A"]
    for name in ("cif_direct", "without_templates"):
        chain = pre.input_set.queries[name].chains[0]
        assert chain.template_alignment_file_path is None
        assert chain.template_entry_chain_ids is None


# ---------------------------------------------------------------------------
# Tier D: legacy TSV log helpers (characterization)
# ---------------------------------------------------------------------------


def test_data_log_to_tsv_writes_header_once(tmp_path):
    tsv = tmp_path / "data_log_1.tsv"
    data_log_to_tsv({"a": 1, "b": 2}, tsv)
    data_log_to_tsv({"a": 3, "b": 4}, tsv)

    lines = tsv.read_text().splitlines()
    assert lines[0] == "a\tb"  # header written once
    assert lines[1] == "1\t2"
    assert lines[2] == "3\t4"
    assert len(lines) == 3


def test_collate_data_logs_merges_and_unlinks(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    f1 = log_dir / "data_log_1.tsv"
    f2 = log_dir / "data_log_2.tsv"
    data_log_to_tsv({"a": 1, "b": 2}, f1)
    data_log_to_tsv({"a": 3, "b": 4}, f2)

    collate_data_logs(log_dir, output_dir, "combined.tsv")

    out = output_dir / "combined.tsv"
    assert out.exists()
    rows = out.read_text().splitlines()
    assert rows[0] == "a\tb"
    assert set(rows[1:]) == {"1\t2", "3\t4"}
    # Source per-worker logs are consumed.
    assert not f1.exists()
    assert not f2.exists()


# ---------------------------------------------------------------------------
# Tier E: cross-query template source isolation (integration, runs __call__)
# ---------------------------------------------------------------------------

MMCIFS_DIR = Path(openfold3.__file__).parent / "tests" / "test_data" / "mmcifs"
TEMPLATE_CIF = "2q2k.cif"


def _m8_hit(path: Path, template_id: str, n: int) -> Path:
    """Minimal ColabFold-style m8: one full-length, identical hit."""
    return _write_file(
        path,
        f"101\t{template_id}\t1.000\t{n}\t0\t0\t1\t{n}\t1\t{n}\t1.0E-40\t300\t{n}M\n",
    )


def _two_source_query_set(tmp_path: Path, order: list[str]) -> InferenceQuerySet:
    """Two queries sharing one sequence, each with a different template alignment.

    2q2k chains B and C are identical 70-residue proteins, so both are valid
    templates for the same query sequence and the two sources stay distinguishable:

      q_custom     alignment (.m8) hitting 2q2k_B  -> 2q2k_B
      q_colabfold  alignment (.m8) hitting 2q2k_C  -> 2q2k_C

    Each yields exactly that when it is the only query in the set.
    """
    seq = get_asym_id_to_canonical_seq_dict(_load_ciffile(MMCIFS_DIR / TEMPLATE_CIF))[
        "B"
    ]
    alignments = {
        "q_custom": _m8_hit(tmp_path / "custom_template.m8", "2q2k_B", len(seq)),
        "q_colabfold": _m8_hit(tmp_path / "colabfold_template.m8", "2q2k_C", len(seq)),
    }
    return InferenceQuerySet(
        queries={
            name: Query(
                chains=[
                    Chain(
                        molecule_type="protein",
                        chain_ids=["A"],
                        sequence=seq,
                        template_alignment_file_path=alignments[name],
                    )
                ]
            )
            for name in order
        }
    )


def test_cif_direct_chains_are_not_preprocessed(tmp_path):
    """Pinned CIFs never touch the cache, precache, structure arrays or RCSB.

    They are read at featurization instead, so an edited file always takes effect.
    """
    cif_path = tmp_path / "inhouse_model.cif"
    shutil.copy(MMCIFS_DIR / TEMPLATE_CIF, cif_path)
    query_sequence = get_asym_id_to_canonical_seq_dict(_load_ciffile(cif_path))["B"]
    query_set = InferenceQuerySet(
        queries={
            "pinned": Query(
                chains=[
                    Chain(
                        molecule_type="protein",
                        chain_ids=["A"],
                        sequence=query_sequence,
                        template_cif_paths=[cif_path],
                        template_cif_chain_ids=["B"],
                    )
                ]
            )
        }
    )
    config = TemplatePreprocessorSettings(
        output_directory=tmp_path / "intermediate",
        create_precache=True,
        preparse_structures=True,
        n_processes=1,
        worker_pool="thread",
    )

    with patch.object(
        template_module, "fetch", side_effect=AssertionError("fetched a template")
    ):
        TemplatePreprocessor(query_set, config)()

    chain = query_set.queries["pinned"].chains[0]
    assert chain.template_cif_paths == [cif_path]
    assert chain.template_alignment_file_path is None
    assert chain.template_entry_chain_ids is None
    for directory in (
        config.cache_directory,
        config.precache_directory,
        config.structure_array_directory,
    ):
        assert (
            directory is None or not directory.exists() or not any(directory.iterdir())
        )


def test_template_hit_twice_is_recorded_once(tmp_path):
    """A template the alignment hits twice yields one template ID.

    The cache entry is keyed by template ID, so the IDs written back to the chain must
    agree with it.
    """
    iqs = _two_source_query_set(tmp_path, ["q_colabfold"])
    aln_path = Path(iqs.queries["q_colabfold"].chains[0].template_alignment_file_path)
    aln_path.write_text(aln_path.read_text() * 2)
    structure_dir = tmp_path / "template_structures"
    structure_dir.mkdir()
    shutil.copy(MMCIFS_DIR / TEMPLATE_CIF, structure_dir / TEMPLATE_CIF)
    settings = TemplatePreprocessorSettings(
        mode="predict",
        output_directory=tmp_path / "template_data",
        structure_directory=structure_dir,
        fetch_missing_structures=False,
        n_processes=1,
        worker_pool="thread",
    )

    TemplatePreprocessor(input_set=iqs, config=settings)()

    assert iqs.queries["q_colabfold"].chains[0].template_entry_chain_ids == ["2q2k_C"]


@pytest.mark.parametrize(
    "order",
    [
        pytest.param(["q_custom", "q_colabfold"], id="custom_declared_first"),
        pytest.param(["q_colabfold", "q_custom"], id="colabfold_declared_first"),
    ],
)
def test_template_sources_do_not_collide_across_queries(tmp_path, order):
    """Queries sharing a sequence must each keep their own template source.

    The cache entry file, the "already processed" set and the template-id write-back
    are all keyed by sequence hash alone, so whichever query is declared first claims
    the sequence and the other silently inherits its templates. Which one wins is
    pure declaration order, so this is asserted both ways round.
    """
    iqs = _two_source_query_set(tmp_path, order)
    structure_dir = tmp_path / "template_structures"
    structure_dir.mkdir()
    shutil.copy(MMCIFS_DIR / TEMPLATE_CIF, structure_dir / TEMPLATE_CIF)

    settings = TemplatePreprocessorSettings(
        mode="predict",
        output_directory=tmp_path / "template_data",
        # Pre-seeded structures + no fetching keeps this offline.
        structure_directory=structure_dir,
        fetch_missing_structures=False,
        n_processes=1,
        worker_pool="thread",
    )

    TemplatePreprocessor(input_set=iqs, config=settings)()

    custom = iqs.queries["q_custom"].chains[0]
    colabfold = iqs.queries["q_colabfold"].chains[0]

    assert custom.template_entry_chain_ids == ["2q2k_B"], (
        "the custom alignment query did not get its own template"
    )
    assert colabfold.template_entry_chain_ids == ["2q2k_C"], (
        "the ColabFold query did not get its own template"
    )
    assert (
        custom.template_alignment_file_path != colabfold.template_alignment_file_path
    ), "both queries were pointed at the same template cache entry"


def test_workers_run_in_separate_processes(tmp_path):
    """Preprocessing in real worker processes gives the same templates.

    The tests around this one run their workers as threads, which start faster. This
    one uses processes, the default, so the preprocessor and its inputs must still
    pickle, and the results must still come back from the workers.
    """
    iqs = _two_source_query_set(tmp_path, ["q_custom", "q_colabfold"])
    structure_dir = tmp_path / "template_structures"
    structure_dir.mkdir()
    shutil.copy(MMCIFS_DIR / TEMPLATE_CIF, structure_dir / TEMPLATE_CIF)
    settings = TemplatePreprocessorSettings(
        mode="predict",
        output_directory=tmp_path / "template_data",
        structure_directory=structure_dir,
        fetch_missing_structures=False,
        n_processes=2,
        worker_pool="process",
        create_logs=True,
    )

    TemplatePreprocessor(input_set=iqs, config=settings)()

    assert iqs.queries["q_custom"].chains[0].template_entry_chain_ids == ["2q2k_B"]
    assert iqs.queries["q_colabfold"].chains[0].template_entry_chain_ids == ["2q2k_C"]
    # Each worker writes its log under its own process ID
    worker_pids = {int(log.stem) for log in settings.log_directory.glob("*.log")}
    assert worker_pids, "no worker wrote a log"
    assert os.getpid() not in worker_pids, "the workers ran in the test process"


def test_requeued_query_set_keeps_cached_templates(tmp_path):
    """A reused query set keeps its cached template entry (issue #420).

    Run 1 preprocesses a ColabFold alignment and writes the cache entry path and
    template ids into the chain. The reused batch mixes that chain, deep-copied
    from run 1's query set, with a raw alignment that run 1 never
    processed, so the write-back still runs while the cached entry is bypassed.
    """
    run_1_qs = _two_source_query_set(tmp_path, ["q_colabfold"])
    structure_dir = tmp_path / "template_structures"
    structure_dir.mkdir()
    shutil.copy(MMCIFS_DIR / TEMPLATE_CIF, structure_dir / TEMPLATE_CIF)
    settings = TemplatePreprocessorSettings(
        mode="predict",
        output_directory=tmp_path / "template_data",
        # Pre-seeded structures + no fetching keeps this offline.
        structure_directory=structure_dir,
        fetch_missing_structures=False,
        n_processes=1,
        worker_pool="thread",
    )

    TemplatePreprocessor(input_set=run_1_qs, config=settings)()

    cached_chain = run_1_qs.queries["q_colabfold"].chains[0]
    cached_path = cached_chain.template_alignment_file_path
    assert cached_path is not None
    assert cached_chain.template_entry_chain_ids == ["2q2k_C"]

    run_2_qs = run_1_qs.model_copy(deep=True)
    fresh_qs = _two_source_query_set(tmp_path, ["q_custom"])
    run_2_qs.queries |= fresh_qs.queries

    preprocessor = TemplatePreprocessor(input_set=run_2_qs, config=settings)
    preprocessor()

    requeued_cached = run_2_qs.queries["q_colabfold"].chains[0]
    assert requeued_cached.template_alignment_file_path == cached_path, (
        "the cached template entry was dropped when the query set was reused"
    )
    assert requeued_cached.template_entry_chain_ids == ["2q2k_C"], (
        "the template ids were dropped when the query set was reused"
    )
    requeued_raw = run_2_qs.queries["q_custom"].chains[0]
    assert requeued_raw.template_entry_chain_ids == ["2q2k_B"], (
        "the raw source in the reused batch was not processed"
    )
    # Only the raw source needs preprocessing; the cached entry must not be
    # re-parsed as an alignment.
    assert len(preprocessor.inputs) == 1


# ---------------------------------------------------------------------------
# Tier F: worker logs (integration, runs __call__)
# ---------------------------------------------------------------------------


def _log_settings(
    tmp_path: Path,
    *,
    create_logs: bool,
    worker_pool: Literal["process", "thread"] = "process",
) -> TemplatePreprocessorSettings:
    structure_dir = tmp_path / "template_structures"
    structure_dir.mkdir()
    shutil.copy(MMCIFS_DIR / TEMPLATE_CIF, structure_dir / TEMPLATE_CIF)
    return TemplatePreprocessorSettings(
        mode="predict",
        output_directory=tmp_path / "template_data",
        # Pre-seeded structures + no fetching keeps this offline.
        structure_directory=structure_dir,
        fetch_missing_structures=False,
        n_processes=1,
        worker_pool=worker_pool,
        create_logs=create_logs,
    )


def test_worker_messages_are_written_to_per_process_logs(tmp_path):
    """With `create_logs`, a worker writes its messages to `<log_directory>/<pid>.log`."""
    iqs = _two_source_query_set(tmp_path, ["q_custom"])
    settings = _log_settings(tmp_path, create_logs=True)

    TemplatePreprocessor(input_set=iqs, config=settings)()

    log_text = "".join(log.read_text() for log in settings.log_directory.glob("*.log"))
    assert "Parsing template alignment" in log_text
    assert "2q2k B added to cache." in log_text


def test_worker_messages_are_dropped_without_create_logs(tmp_path, caplog):
    """Without `create_logs`, worker messages reach no handler at all.

    Workers log unconditionally, to a stand-in that drops everything when logs are
    off; none of it may leak to the root logger, even when that would show it.
    """
    iqs = _two_source_query_set(tmp_path, ["q_custom", "q_colabfold"])
    # Thread workers, so caplog would see their records
    settings = _log_settings(tmp_path, create_logs=False, worker_pool="thread")

    with caplog.at_level("DEBUG"):
        TemplatePreprocessor(input_set=iqs, config=settings)()

    assert iqs.queries["q_custom"].chains[0].template_entry_chain_ids == ["2q2k_B"]
    worker_records = [
        record
        for record in caplog.records
        if record.name.startswith("template_preprocess")
    ]
    assert worker_records == []

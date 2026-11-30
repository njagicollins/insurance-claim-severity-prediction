"""Fire drills for the document store: one file per note, exact text, an index that points right."""

import pandas as pd
import pytest

from claim_severity.source_systems.documents import INDEX_FILE, store_notes

NOTES = pd.DataFrame(
    {
        "note_id": ["NTE-0000001", "NTE-0000002", "NTE-0000003"],
        "claim_id": ["CLM-0000001", "CLM-0000001", "CLM-0000002"],
        "note_date": ["2023-05-01", "2023-06-15", "2023-05-20"],
        "adjuster_id": ["ADJ-001", "ADJ-001", "ADJ-002"],
        "note_type": ["first_notice", "review", "first_notice"],
        "note_text": [
            "Initial report: insd vehicle rear-ended. clmt John Smith, ph 555-0101.",
            'Reserve up. clmt says "back pain" N/A',
            "NEW CLAIM: SLIP AND FALL. NO INJ REPORTED",
        ],
    }
)


@pytest.fixture
def notes_csv(tmp_path):
    path = tmp_path / "raw" / "notes.csv"
    path.parent.mkdir()
    NOTES.to_csv(path, index=False)
    return path


def test_every_note_gets_its_own_file_with_the_exact_text(notes_csv, tmp_path):
    documents = tmp_path / "documents"
    assert store_notes(notes_csv, documents) == 3
    index = pd.read_csv(documents / INDEX_FILE, dtype=str)
    for path, original in zip(index["path"], NOTES["note_text"], strict=True):
        assert (documents / path).read_text(encoding="utf-8") == original


def test_notes_are_filed_by_month(notes_csv, tmp_path):
    documents = tmp_path / "documents"
    store_notes(notes_csv, documents)
    assert (documents / "notes" / "2023-05" / "NTE-0000001.txt").is_file()
    assert (documents / "notes" / "2023-06" / "NTE-0000002.txt").is_file()


def test_index_describes_each_note_without_its_text(notes_csv, tmp_path):
    documents = tmp_path / "documents"
    store_notes(notes_csv, documents)
    index = pd.read_csv(documents / INDEX_FILE, dtype=str)
    assert "note_text" not in index.columns
    assert {"note_id", "claim_id", "note_date", "path", "_source_file", "_loaded_at"} <= set(
        index.columns
    )


def test_re_running_removes_files_from_an_older_load(notes_csv, tmp_path):
    documents = tmp_path / "documents"
    store_notes(notes_csv, documents)
    stale = documents / "notes" / "1999-01" / "NTE-OLD.txt"
    stale.parent.mkdir()
    stale.write_text("from an old load", encoding="utf-8")
    store_notes(notes_csv, documents)
    assert not stale.exists()
    assert not stale.parent.exists()  # the emptied folder is gone too
    assert len(list((documents / "notes").rglob("*.txt"))) == 3


def test_missing_export_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data_generation"):
        store_notes(tmp_path / "raw" / "notes.csv", tmp_path / "documents")

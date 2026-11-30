"""Store the adjuster notes as documents: one text file per note, plus an index.

This stands in for IBM FileNet, where every note is a separate document and a catalogue
(the index) records what each one is about and where it lives. Like landing, it copies
and never fixes: each file holds the note text exactly as exported.

Layout (inside the documents folder):
    notes/2023-05/NTE-0001234.txt   one file per note, in a folder per month
    index.csv                       note_id, claim_id, note_date, ..., path to the file
"""

import logging
from datetime import UTC, datetime
from pathlib import Path

from claim_severity.source_systems.landing import read_raw_csv

logger = logging.getLogger(__name__)

NOTES_FOLDER = "notes"
INDEX_FILE = "index.csv"


def store_notes(notes_csv: Path, documents_dir: Path) -> int:
    """Write every note to its own text file and save the index. Safe to re-run."""
    if not notes_csv.is_file():
        raise FileNotFoundError(
            f"No notes export at {notes_csv}. Run `python -m claim_severity.data_generation` first."
        )
    notes = read_raw_csv(notes_csv)
    loaded_at = datetime.now(UTC).isoformat(timespec="seconds")

    # No index while files are being written, so a half-finished store is never trusted.
    index_file = documents_dir / INDEX_FILE
    index_file.unlink(missing_ok=True)

    paths = NOTES_FOLDER + "/" + notes["note_date"].str[:7] + "/" + notes["note_id"] + ".txt"
    for folder in paths.str.rsplit("/", n=1).str[0].unique():
        (documents_dir / folder).mkdir(parents=True, exist_ok=True)
    for path, text in zip(paths, notes["note_text"].fillna(""), strict=True):
        (documents_dir / path).write_text(text, encoding="utf-8", newline="")  # overwrites
    _remove_leftovers(documents_dir, set(paths))

    # The index goes last: if anything above failed, there is no index pointing at gaps.
    index = notes.drop(columns="note_text").assign(
        path=paths, _source_file=notes_csv.name, _loaded_at=loaded_at
    )
    index.to_csv(index_file, index=False)
    logger.info("Stored %s notes in %s", f"{len(index):,}", documents_dir)
    return len(index)


def _remove_leftovers(documents_dir: Path, keep: set[str]) -> None:
    """Delete note files (and emptied folders) from an earlier load that are not in this export."""
    for file in (documents_dir / NOTES_FOLDER).rglob("*.txt"):
        if file.relative_to(documents_dir).as_posix() not in keep:
            file.unlink()
    for folder in (documents_dir / NOTES_FOLDER).iterdir():
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()

from __future__ import annotations

import json
import lzma
import zipfile
from pathlib import Path

import pytest

from radiotwin.data.download import (
    decompress_xz_files,
    download_locked_dataset,
    file_checksum,
    safe_extract_zip,
    select_latest_record,
    verify_checksum,
)


def _record(record_id: int, date: str) -> dict:
    return {
        "id": record_id,
        "status": "published",
        "files": [{"key": "a.zip", "size": 1, "checksum": "md5:abc", "links": {"self": "u"}}],
        "metadata": {"publication_date": date},
    }


def test_the_newest_published_release_is_chosen() -> None:
    records = [_record(1, "2024-01-01"), _record(9, "2026-07-15"), _record(5, "2025-03-02")]
    assert select_latest_record(records)["id"] == 9


def test_drafts_and_empty_records_are_ignored() -> None:
    draft = {**_record(11, "2027-01-01"), "status": "draft"}
    empty = {**_record(12, "2027-01-01"), "files": []}
    assert select_latest_record([draft, empty, _record(3, "2024-01-01")])["id"] == 3


def test_a_release_with_nothing_usable_is_an_error() -> None:
    with pytest.raises(ValueError, match="no public release"):
        select_latest_record([{**_record(1, "2024-01-01"), "files": []}])


def test_checksum_mismatch_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "payload.bin"
    target.write_bytes(b"vienna")
    verify_checksum(target, "md5", file_checksum(target, "md5"))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_checksum(target, "md5", "0" * 32)


def test_archive_members_cannot_escape_the_extraction_directory(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escaped.txt", "no")
    with pytest.raises(ValueError, match="Unsafe archive member"):
        safe_extract_zip(archive, tmp_path / "out")
    assert not (tmp_path / "escaped.txt").exists()


def test_absolute_member_paths_are_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "abs.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("/etc/passwd", "no")
    with pytest.raises(ValueError, match="Unsafe archive member"):
        safe_extract_zip(archive, tmp_path / "out")


def test_a_normal_archive_extracts(tmp_path: Path) -> None:
    archive = tmp_path / "good.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("data/readme.txt", "hello")
    target = tmp_path / "out"
    safe_extract_zip(archive, target)
    assert (target / "data" / "readme.txt").read_text() == "hello"


def test_an_existing_directory_is_never_overwritten(tmp_path: Path) -> None:
    archive = tmp_path / "good.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("x.txt", "hello")
    target = tmp_path / "out"
    target.mkdir()
    with pytest.raises(FileExistsError):
        safe_extract_zip(archive, target)


def test_xz_release_files_are_expanded_once(tmp_path: Path) -> None:
    source = tmp_path / "city.tif.xz"
    source.write_bytes(lzma.compress(b"raster"))

    decompress_xz_files(tmp_path)
    target = tmp_path / "city.tif"
    assert target.read_bytes() == b"raster"

    target.write_bytes(b"keep existing")
    decompress_xz_files(tmp_path)
    assert target.read_bytes() == b"keep existing"


def test_locked_download_uses_the_configured_raw_directory(tmp_path: Path) -> None:
    raw = tmp_path / "custom" / "raw-data"
    raw.mkdir(parents=True)
    archive = raw / "release.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("release/readme.txt", "hello")
    lock = tmp_path / "locks" / "dataset.lock.json"
    lock.parent.mkdir()
    lock.write_text(
        json.dumps(
            {
                "filename": archive.name,
                "size_bytes": archive.stat().st_size,
                "checksum": {"algorithm": "md5", "value": file_checksum(archive)},
                "download_url": "unused",
                "declared_version": "v-test",
            }
        ),
        encoding="utf-8",
    )

    download_locked_dataset(lock, raw)
    assert (raw / "v-test" / "release" / "readme.txt").read_text() == "hello"

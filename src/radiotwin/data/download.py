from __future__ import annotations

import hashlib
import json
import lzma
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

ZENODO_SEARCH = "https://zenodo.org/api/records/"


def select_latest_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    public = [r for r in records if r.get("status") == "published" and r.get("files")]
    if not public:
        raise ValueError("Zenodo returned no public release with files")
    return max(public, key=lambda r: (r["metadata"]["publication_date"], int(r["id"])))


def resolve_release(concept_record_id: str = "18322065") -> dict[str, Any]:
    response = httpx.get(
        ZENODO_SEARCH,
        params={"q": f"conceptrecid:{concept_record_id}", "sort": "mostrecent", "size": 25},
        timeout=30,
        follow_redirects=True,
    )
    response.raise_for_status()
    record = select_latest_record(response.json()["hits"]["hits"])
    file_info = record["files"][0]
    filename = file_info["key"]
    version = filename.removeprefix("Vienna-full-4G-5G-dataset-").removesuffix(".zip")
    algorithm, checksum = file_info["checksum"].split(":", 1)
    return {
        "concept_doi": record["conceptdoi"],
        "concept_record_id": record["conceptrecid"],
        "record_id": str(record["id"]),
        "declared_version": version,
        "filename": filename,
        "size_bytes": file_info["size"],
        "checksum": {"algorithm": algorithm, "value": checksum},
        "publication_date": record["metadata"]["publication_date"],
        "download_url": file_info["links"]["self"],
        "record_url": record["links"]["self_html"],
        "resolution": "latest public release returned by the Zenodo records API",
    }


def file_checksum(path: Path, algorithm: str = "md5") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksum(path: Path, algorithm: str, expected: str) -> None:
    actual = file_checksum(path, algorithm)
    if actual.lower() != expected.lower():
        raise ValueError(f"Checksum mismatch for {path}: expected {expected}, got {actual}")


def _safe_member_path(target: Path, name: str) -> Path:
    posix = PurePosixPath(name)
    if posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"Unsafe archive member: {name}")
    destination = (target / Path(*posix.parts)).resolve()
    if target.resolve() not in destination.parents and destination != target.resolve():
        raise ValueError(f"Archive member escapes extraction root: {name}")
    return destination


def safe_extract_zip(archive: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite extraction directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="radiotwin-extract-", dir=target.parent) as temp:
        staging = Path(temp) / "payload"
        staging.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                destination = _safe_member_path(staging, info.filename)
                if info.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
        staging.replace(target)


def decompress_xz_files(root: Path) -> None:
    """Expand release files stored as ``.xz`` without replacing existing outputs."""
    for source in sorted(root.rglob("*.xz")):
        destination = source.with_suffix("")
        if destination.exists():
            continue
        partial = destination.with_suffix(destination.suffix + ".part")
        try:
            with lzma.open(source, "rb") as compressed, partial.open("wb") as output:
                shutil.copyfileobj(compressed, output, length=8 * 1024 * 1024)
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)


def _download(url: str, destination: Path, expected_size: int) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with httpx.stream("GET", url, headers=headers, timeout=None, follow_redirects=True) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            partial.unlink()
            return _download(url, destination, expected_size)
        mode = "ab" if offset else "wb"
        with partial.open(mode) as handle:
            for block in response.iter_bytes(8 * 1024 * 1024):
                handle.write(block)
    if partial.stat().st_size != expected_size:
        raise ValueError(
            f"Downloaded size mismatch: expected {expected_size}, got {partial.stat().st_size}"
        )
    partial.replace(destination)


def describe_record(record_id: str) -> dict[str, Any]:
    response = httpx.get(f"{ZENODO_SEARCH}{record_id}", timeout=30, follow_redirects=True)
    response.raise_for_status()
    record = response.json()
    file_info = record["files"][0]
    filename = file_info["key"]
    algorithm, checksum = file_info["checksum"].split(":", 1)
    return {
        "concept_doi": record.get("conceptdoi"),
        "record_id": str(record["id"]),
        "declared_version": filename.removeprefix("Vienna-full-4G-5G-dataset-").removesuffix(
            ".zip"
        ),
        "filename": filename,
        "size_bytes": file_info["size"],
        "checksum": {"algorithm": algorithm, "value": checksum},
        "publication_date": record["metadata"]["publication_date"],
        "download_url": file_info["links"]["self"],
        "record_url": record["links"]["self_html"],
        "resolution": f"explicitly requested Zenodo record {record_id}",
    }


def fetch_dataset(config: Any, record_id: str | None = None) -> None:
    """Resolve a release, then download, verify and extract it under the raw data directory.

    An existing lock is reused untouched, so re-running this is reproducible. Delete the lock,
    or pass a record id, to move to a different release.
    """
    lock_path = Path(config.paths.raw).parent / "dataset.lock.json"
    if record_id or not lock_path.exists():
        release = describe_record(record_id) if record_id else resolve_release()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    download_locked_dataset(lock_path, Path(config.paths.raw))


def download_locked_dataset(lock_path: Path, raw: Path | None = None) -> None:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    raw = raw or lock_path.parent / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / lock["filename"]
    if not archive.exists():
        _download(lock["download_url"], archive, lock["size_bytes"])
    verify_checksum(archive, lock["checksum"]["algorithm"], lock["checksum"]["value"])
    extracted = raw / lock["declared_version"]
    marker = extracted / ".radiotwin-extracted.json"
    if not marker.exists():
        safe_extract_zip(archive, extracted)
        marker.write_text(
            json.dumps({"archive": archive.name, "checksum": lock["checksum"]}, indent=2),
            encoding="utf-8",
        )
    decompress_xz_files(extracted)
    print(f"Archive: {archive.resolve()} ({archive.stat().st_size} bytes)")
    print(f"Extracted: {extracted.resolve()}")

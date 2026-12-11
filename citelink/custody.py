"""Deterministic sealing and guarded unsealing of test-set archives."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
import tarfile
import tempfile
from io import BytesIO
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Sequence

REQUIRED_CHECKS = ("harness_dev_ok", "outputs_complete_dev", "retries_exhausted",
                   "procedure_hash_registered")
_PACKAGE_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MANIFEST = "PACKAGE.json"


class CustodyError(Exception):
    """Signal a test-set custody violation."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hexadecimal digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_package_id(package_id: str) -> None:
    if not isinstance(package_id, str) or not _PACKAGE_ID.fullmatch(package_id):
        raise CustodyError(f"invalid package_id: {package_id!r}")


def _tar_info(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o644
    return info


def seal(files: Sequence[Path], base: Path, out_tar: Path, package_id: str) -> str:
    """Create a deterministic uncompressed archive and return its digest."""
    _validate_package_id(package_id)
    base_resolved = base.resolve()
    members = []
    for path in files:
        path = Path(path)
        try:
            arcname = path.resolve().relative_to(base_resolved).as_posix()
        except ValueError as exc:
            raise CustodyError(f"file is outside base: {path}") from exc
        try:
            metadata = path.lstat()
        except OSError as exc:
            raise CustodyError(f"cannot stat file: {path}") from exc
        if not stat.S_ISREG(metadata.st_mode):
            raise CustodyError(f"not a regular file: {path}")
        members.append((arcname, path, metadata.st_size))

    members.sort()
    arcnames = [arcname for arcname, _, _ in members]
    if _MANIFEST in arcnames:
        raise CustodyError(f"reserved archive member: {_MANIFEST}")
    if len(arcnames) != len(set(arcnames)):
        raise CustodyError("duplicate archive member")
    manifest = json.dumps(
        {"package_id": package_id, "files": arcnames},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8") + b"\n"
    with tarfile.open(out_tar, mode="w", format=tarfile.GNU_FORMAT) as archive:
        archive.addfile(_tar_info(_MANIFEST, len(manifest)), BytesIO(manifest))
        for arcname, path, size in members:
            with path.open("rb") as source:
                archive.addfile(_tar_info(arcname, size), source)
    return sha256_file(out_tar)


def register(registry_path: Path, package_id: str, sha256: str) -> None:
    """Add a package digest to a JSON registry without replacing an existing ID."""
    _validate_package_id(package_id)
    if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
        raise CustodyError("invalid SHA-256 digest")
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        registry = {}
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CustodyError("registry is invalid") from exc
    if not isinstance(registry, dict):
        raise CustodyError("registry must be a JSON object")
    if package_id in registry:
        raise CustodyError(f"package_id is already registered: {package_id}")
    registry[package_id] = sha256
    serialized = json.dumps(registry, sort_keys=True, separators=(",", ":")) + "\n"
    try:
        if registry_path.exists():
            registry_path.write_text(serialized, encoding="utf-8")
        else:
            with registry_path.open("x", encoding="utf-8") as output:
                output.write(serialized)
    except FileExistsError as exc:
        raise CustodyError("registry was created concurrently") from exc
    except OSError as exc:
        raise CustodyError("registry could not be written") from exc


def _registered_digest(registry_path: Path, package_id: str) -> str:
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CustodyError("registry is missing or invalid") from exc
    if not isinstance(registry, dict):
        raise CustodyError("registry must be a JSON object")
    try:
        digest = registry[package_id]
    except KeyError as exc:
        raise CustodyError(f"package_id is not registered: {package_id}") from exc
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise CustodyError(f"registered digest is invalid for: {package_id}")
    return digest


def _read_abort_checks(path: Path) -> dict:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CustodyError("abort checks are missing or invalid") from exc
    if not isinstance(parsed, dict):
        raise CustodyError("abort checks must be a JSON object")
    missing = [name for name in REQUIRED_CHECKS if name not in parsed]
    if missing:
        raise CustodyError(f"missing abort checks: {', '.join(missing)}")
    failed = sorted(name for name in REQUIRED_CHECKS if parsed[name] is not True)
    if failed:
        raise CustodyError(f"abort checks not exactly true: {', '.join(failed)}")
    return parsed


def _validated_members(archive: tarfile.TarFile, package_id: str, dest: Path) -> list[tuple[tarfile.TarInfo, Path]]:
    members = archive.getmembers()
    if not members or members[0].name != _MANIFEST or not members[0].isreg():
        raise CustodyError("archive must begin with PACKAGE.json")
    try:
        manifest_source = archive.extractfile(members[0])
        if manifest_source is None:
            raise CustodyError("cannot read PACKAGE.json")
        with manifest_source:
            manifest = json.loads(manifest_source.read().decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CustodyError("PACKAGE.json is invalid") from exc
    if not isinstance(manifest, dict) or manifest.get("package_id") != package_id:
        raise CustodyError("archive package_id does not match requested package_id")

    destination = dest.resolve()
    validated = []
    seen = set()
    payload_files = []
    for member in members:
        member_path = PurePosixPath(member.name)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise CustodyError(f"unsafe archive member: {member.name}")
        if not (member.isreg() or member.isdir()):
            raise CustodyError(f"unsupported archive member: {member.name}")
        if member.name in seen:
            raise CustodyError(f"duplicate archive member: {member.name}")
        seen.add(member.name)
        if member.isreg() and member.name != _MANIFEST:
            payload_files.append(member.name)
        target = (dest / Path(*member_path.parts)).resolve()
        try:
            target.relative_to(destination)
        except ValueError as exc:
            raise CustodyError(f"archive member escapes destination: {member.name}") from exc
        validated.append((member, target))
    if manifest.get("files") != sorted(payload_files):
        raise CustodyError("PACKAGE.json files do not match archive members")
    return validated


def _reserve_opening(marker: Path, package_id: str, sha256: str, started_at: str) -> None:
    record = {"state": "opening", "package_id": package_id, "sha256": sha256, "started_at": started_at}
    try:
        with marker.open("x", encoding="utf-8") as output:
            json.dump(record, output, sort_keys=True, separators=(",", ":"))
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
    except FileExistsError as exc:
        raise CustodyError("archive has already been unsealed") from exc
    except OSError as exc:
        raise CustodyError("opening record could not be reserved") from exc


def _atomic_write_json(path: Path, record: dict) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as output:
            temporary_path = Path(output.name)
            json.dump(record, output, sort_keys=True, separators=(",", ":"))
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    except OSError as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except OSError:
                pass
        raise CustodyError(f"custody record could not be written: {path}") from exc


def unseal(
    tar_path: Path,
    registry_path: Path,
    package_id: str,
    dest: Path,
    abort_checks: Path,
) -> Path:
    """Open one registered package once; the four abort checks are caller-attested."""
    _validate_package_id(package_id)
    expected_sha256 = _registered_digest(registry_path, package_id)
    try:
        actual_sha256 = sha256_file(tar_path)
    except OSError as exc:
        raise CustodyError("archive could not be read") from exc
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise CustodyError("archive SHA-256 does not match")
    checks = _read_abort_checks(abort_checks)

    marker = dest / "UNSEALED.json"
    archive_marker = Path(str(tar_path) + ".unsealed.json")
    try:
        with tarfile.open(tar_path, mode="r:") as archive:
            validated = _validated_members(archive, package_id, dest)
            if os.path.lexists(dest):
                raise CustodyError(f"destination already exists: {dest}")
            started_at = datetime.now(timezone.utc).isoformat()
            _reserve_opening(archive_marker, package_id, actual_sha256, started_at)

            dest.mkdir(parents=True, exist_ok=False)
            for member, target in validated:
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise CustodyError(f"cannot read archive member: {member.name}")
                with source, target.open("wb") as output:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
    except (OSError, tarfile.TarError) as exc:
        raise CustodyError("archive could not be safely extracted") from exc

    record = {
        "state": "opened",
        "sha256": actual_sha256,
        "started_at": started_at,
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "abort_checks": checks,
        "package_id": package_id,
    }
    _atomic_write_json(marker, record)
    _atomic_write_json(archive_marker, record)
    return dest

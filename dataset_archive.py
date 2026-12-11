import hashlib
import json
import re
from datetime import datetime
from shutil import rmtree
from uuid import uuid4

from config import MODEL_PATH, RESULT_PATH, ROOT, SESSION_REDO_FILE
from utils import atomic_write


RESET_RECORD = ".new-dataset.json"


def active_files(directory, empty_csvs):
    files = {
        f"dataset/{name}": (directory / name, header)
        for name, header in empty_csvs.items()
    }
    files[f"dataset/{SESSION_REDO_FILE}"] = (directory / SESSION_REDO_FILE, None)
    for path in (MODEL_PATH, RESULT_PATH):
        relative = path.relative_to(ROOT)
        files[relative.as_posix()] = (directory.parent / relative, None)
    return files


def read_optional(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


# Archive creation
def archive_dataset(directory, empty_csvs, verify_dataset):
    files = active_files(directory, empty_csvs)
    snapshot = {name: read_optional(path) for name, (path, _) in files.items()}
    archive_root = directory.parent / "archives"
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    archive = archive_root / f"{stamp}_{uuid4().hex}"
    staging = archive.with_name(f".staging-{archive.name}")
    staging.mkdir(parents=True, exist_ok=False)

    try:
        checksums = {}
        for name, content in snapshot.items():
            if content is None:
                continue
            target = staging / name
            atomic_write(target, content)
            if target.read_bytes() != content:
                raise OSError(f"Archive copy did not match {name}.")
            checksums[name] = hashlib.sha256(content).hexdigest()

        verify_dataset()
        if any(
            read_optional(path) != snapshot[name] for name, (path, _) in files.items()
        ):
            raise OSError("Active files changed during archiving. Try again.")
        if archive.exists():
            raise FileExistsError(f"Archive already exists: {archive.name}. Try again.")
        staging.rename(archive)
    finally:
        if staging.exists():
            rmtree(staging, ignore_errors=True)

    # A verified archive remains available throughout the active reset.
    record = {"archive": archive.name, "checksums": checksums}
    atomic_write(directory / RESET_RECORD, json.dumps(record).encode("utf-8"))
    recover_new_dataset(directory, empty_csvs)
    return archive


# Restart recovery
def recover_new_dataset(directory, empty_csvs):
    record_path = directory / RESET_RECORD
    content = read_optional(record_path)
    if content is None:
        return

    try:
        record = json.loads(content)
        name = record["archive"]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{6}_[0-9a-f]{32}", name):
            raise ValueError("Invalid archive folder name.")
        checksums = record["checksums"]
        files = active_files(directory, empty_csvs)
        required = {f"dataset/{filename}" for filename in empty_csvs}
        if not isinstance(checksums, dict):
            raise ValueError("Invalid archive checksums.")
        if not required <= checksums.keys() <= files.keys():
            raise ValueError("Invalid archive file list.")

        archive = directory.parent / "archives" / name
        changes = []
        for relative, (path, empty) in files.items():
            original = None
            if relative in checksums:
                original = (archive / relative).read_bytes()
                if hashlib.sha256(original).hexdigest() != checksums[relative]:
                    raise ValueError(f"Archive verification failed for {relative}.")

            current = read_optional(path)
            if current == empty:
                continue
            if current != original:
                raise ValueError(f"{relative} changed during the reset.")
            changes.append((path, current, empty))

        for path, before, empty in changes:
            if read_optional(path) != before:
                raise ValueError(f"{path.name} changed during the reset.")
            if empty is None:
                path.unlink()
            else:
                atomic_write(path, empty)
        record_path.unlink()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise OSError(
            "Dataset reset is pending. Check the archive and close any programs "
            f"using the active files, then reload. {error}"
        ) from error
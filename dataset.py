import csv
import hashlib
import io
import json
from collections import Counter
from datetime import datetime
from uuid import UUID, uuid4

from config import (
    DATASET_DIR,
    FEATURE_COLUMNS,
    LABELS,
    SAMPLES_PER_GESTURE,
    SESSIONS,
    SESSION_REDO_FILE,
)
from dataset_archive import RESET_RECORD, archive_dataset, recover_new_dataset
from utils import atomic_write, preprocess_landmarks, utc_timestamp


# CSV schema
SAMPLE_COLUMNS = (
    "sample_id", "session_id", "consent_id", "timestamp", "label", *FEATURE_COLUMNS
)
SESSION_COLUMNS = (
    "session_id", "session_number", "participant_id", "suggested_condition",
    "actual_condition", "consent_id", "consent_status", "consent_timestamp",
    "closed_at",
)


class DatasetError(ValueError):
    pass


def read_bytes(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return b""


def read_csv(path, content, columns):
    if not content.strip():
        return []

    try:
        stream = io.StringIO(content.decode("utf-8-sig"), newline="")
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != columns:
            raise DatasetError(f"{path.name} has an unexpected column layout.")

        rows = list(reader)
        for number, row in enumerate(rows, start=2):
            if None in row or None in row.values():
                raise DatasetError(f"{path.name}, row {number}. Incorrect cell count.")
        return rows
    except (UnicodeError, csv.Error) as error:
        raise DatasetError(f"{path.name} is not a readable UTF-8 CSV.") from error


def encode_csv(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def write_csv(path, previous, columns, rows):
    if read_bytes(path) != previous:
        raise DatasetError(f"{path.name} changed on disk. Return to Home to reload.")

    content = encode_csv(columns, rows)
    atomic_write(path, content)
    return content


# Validation
def valid_id(value):
    try:
        return UUID(value).hex == value
    except (ValueError, TypeError):
        return False


def parse_timestamp(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError("A timezone is required.")
    return timestamp


def validate_sessions(rows):
    latest_by_number = {}
    grants = {}
    number_by_id = {}

    for row_number, row in enumerate(rows, start=2):
        try:
            number = int(row["session_number"])
            session_id = row["session_id"]
            consent_id = row["consent_id"]
            participant = row["participant_id"]
            identifiers = (session_id, consent_id, participant)
            if not all(valid_id(value) for value in identifiers):
                raise ValueError("Invalid session, consent or participant identifier.")
            if not 1 <= number <= len(SESSIONS):
                raise ValueError("Session number is outside the collection plan.")
            if row["suggested_condition"] != SESSIONS[number - 1][0]:
                raise ValueError("Suggested condition does not match the session.")
            if consent_id in grants or row["consent_status"] != "granted":
                raise ValueError("Consent must be granted with a unique identifier.")

            consent_time = parse_timestamp(row["consent_timestamp"])
            if row["closed_at"] and parse_timestamp(row["closed_at"]) < consent_time:
                raise ValueError("Session was closed before consent was granted.")

            previous = latest_by_number.get(number)
            if previous:
                if previous["closed_at"] or previous["session_id"] != session_id:
                    raise ValueError("A resumed session must keep its open session ID.")
            elif number != len(latest_by_number) + 1:
                raise ValueError("Sessions must start in order.")

            earlier = latest_by_number.get(number - 1)
            if number > 1 and (not earlier or not earlier["closed_at"]):
                raise ValueError("Finish the preceding session first.")
            if participant != rows[0]["participant_id"]:
                raise ValueError("This collection is designed for one participant.")
            if number_by_id.setdefault(session_id, number) != number:
                raise ValueError("Each session number needs its own session ID.")

            latest_by_number[number] = row
            grants[consent_id] = row
        except ValueError as error:
            raise DatasetError(f"sessions.csv, row {row_number}. {error}") from error

    return latest_by_number, grants


def validate_samples(rows, grants, latest_by_number):
    sample_ids = set()
    counts = Counter()

    for row_number, row in enumerate(rows, start=2):
        try:
            sample_id = row["sample_id"]
            session_id = row["session_id"]
            label = row["label"]
            grant = grants.get(row["consent_id"])

            if not valid_id(sample_id) or sample_id in sample_ids:
                raise ValueError("Sample IDs must be valid and unique.")
            if grant is None or grant["session_id"] != session_id:
                raise ValueError("Each sample needs consent from its own session.")
            if label not in LABELS:
                raise ValueError(f"Unknown gesture label {label!r}.")

            timestamp = parse_timestamp(row["timestamp"])
            closed_at = latest_by_number[int(grant["session_number"])]["closed_at"]
            if timestamp < parse_timestamp(grant["consent_timestamp"]):
                raise ValueError("Sample was captured before consent was granted.")
            if closed_at and timestamp > parse_timestamp(closed_at):
                raise ValueError("Sample was captured after its session closed.")

            preprocess_landmarks([row[column] for column in FEATURE_COLUMNS])
            sample_ids.add(sample_id)
            counts[session_id, label] += 1
            if counts[session_id, label] > SAMPLES_PER_GESTURE:
                raise ValueError("Gesture exceeds the session sample target.")
        except ValueError as error:
            raise DatasetError(f"gestures.csv, row {row_number}. {error}") from error

    for row in latest_by_number.values():
        targets_met = all(
            counts[row["session_id"], label] == SAMPLES_PER_GESTURE for label in LABELS
        )
        if row["closed_at"] and not targets_met:
            number = row["session_number"]
            raise DatasetError(f"Closed session {number} has missing samples.")


# Dataset state and persistence
class Dataset:
    def __init__(self, directory=DATASET_DIR):
        self.directory = directory
        self.sample_path = directory / "gestures.csv"
        self.session_path = directory / "sessions.csv"
        self.redo_path = directory / SESSION_REDO_FILE
        self.empty_csvs = {
            self.sample_path.name: encode_csv(SAMPLE_COLUMNS, []),
            self.session_path.name: encode_csv(SESSION_COLUMNS, []),
        }
        recover_new_dataset(directory, self.empty_csvs)
        self._recover_redo()
        self._load()

    def _load(self):
        self.redo_bytes = read_bytes(self.redo_path)
        redo_state = json.loads(self.redo_bytes) if self.redo_bytes else {}
        self.redone_number = redo_state.get("session_number", 0)
        self.sample_bytes = read_bytes(self.sample_path)
        self.session_bytes = read_bytes(self.session_path)
        self.samples = read_csv(self.sample_path, self.sample_bytes, SAMPLE_COLUMNS)
        self.sessions = read_csv(self.session_path, self.session_bytes, SESSION_COLUMNS)
        self.latest, grants = validate_sessions(self.sessions)
        validate_samples(self.samples, grants, self.latest)

    @property
    def finished_sessions(self):
        return sum(bool(row["closed_at"]) for row in self.latest.values())

    @property
    def next_number(self):
        return self.finished_sessions + 1

    @property
    def complete(self):
        return self.finished_sessions == len(SESSIONS)

    @property
    def redoable_session(self):
        if self.next_number in self.latest or self.next_number == self.redone_number:
            return None
        return self.latest.get(self.finished_sessions)

    @property
    def fingerprint(self):
        digest = hashlib.sha256(self.sample_bytes)
        digest.update(b"\0")
        digest.update(self.session_bytes)
        return digest.hexdigest()

    def verify_unchanged(self):
        if (self.directory / RESET_RECORD).exists():
            raise DatasetError("A dataset reset is pending. Return Home to recover it.")

        snapshots = (
            (self.sample_path, self.sample_bytes),
            (self.session_path, self.session_bytes),
            (self.redo_path, self.redo_bytes),
        )
        for path, content in snapshots:
            if read_bytes(path) != content:
                raise DatasetError(f"{path.name} changed. Return Home to reload it.")

    def counts(self, session_id=None):
        return Counter(
            row["label"] for row in self.samples
            if session_id is None or row["session_id"] == session_id
        )

    def grant_consent(self, agreed, condition):
        if not agreed or self.complete:
            raise DatasetError("An open session and participant consent are required.")

        self.verify_unchanged()
        number = self.next_number
        previous = self.latest.get(number)
        condition = condition.strip()
        if not condition and previous:
            condition = previous["actual_condition"]
        participant = (
            self.sessions[0]["participant_id"] if self.sessions else uuid4().hex
        )
        row = {
            "session_id": previous["session_id"] if previous else uuid4().hex,
            "session_number": str(number),
            "participant_id": participant,
            "suggested_condition": SESSIONS[number - 1][0],
            "actual_condition": condition,
            "consent_id": uuid4().hex,
            "consent_status": "granted",
            "consent_timestamp": utc_timestamp(),
            "closed_at": "",
        }
        self._save_sessions([*self.sessions, row])
        return row

    def add_sample(self, grant, label, coordinates):
        self._check_open(grant)
        counts = self.counts(grant["session_id"])
        if label not in LABELS or counts[label] >= SAMPLES_PER_GESTURE:
            raise DatasetError("Choose a gesture with samples still to collect.")

        try:
            preprocess_landmarks(coordinates)
        except ValueError as error:
            raise DatasetError(str(error)) from error
        row = {
            "sample_id": uuid4().hex,
            "session_id": grant["session_id"],
            "consent_id": grant["consent_id"],
            "timestamp": utc_timestamp(),
            "label": label,
        }
        row.update(zip(FEATURE_COLUMNS, (repr(float(value)) for value in coordinates)))
        self._save_samples([*self.samples, row])

    def undo(self, grant):
        self._check_open(grant)
        for index in range(len(self.samples) - 1, -1, -1):
            row = self.samples[index]
            if row["session_id"] == grant["session_id"]:
                self._save_samples(self.samples[:index] + self.samples[index + 1:])
                return row["label"]
        return None

    def finish_session(self, grant):
        self._check_open(grant)
        counts = self.counts(grant["session_id"])
        if any(counts[label] != SAMPLES_PER_GESTURE for label in LABELS):
            raise DatasetError("Collect all three gesture targets before finishing.")

        closed = {**grant, "closed_at": utc_timestamp()}
        self._save_sessions([*self.sessions[:-1], closed])

    def start_new_dataset(self):
        if not self.complete:
            raise DatasetError("Finish all five sessions before creating a dataset.")
        self.verify_unchanged()
        archive = archive_dataset(
            self.directory, self.empty_csvs, self.verify_unchanged
        )
        self._load()
        return archive

    # Redo recovery
    def redo_latest_session(self, session_id):
        self.verify_unchanged()
        latest = self.redoable_session
        if not latest or latest["session_id"] != session_id:
            raise DatasetError("Only the latest finished session can be redone.")

        samples = [row for row in self.samples if row["session_id"] != session_id]
        sessions = [row for row in self.sessions if row["session_id"] != session_id]
        changes = {}
        for path, original, columns, rows in (
            (self.sample_path, self.sample_bytes, SAMPLE_COLUMNS, samples),
            (self.session_path, self.session_bytes, SESSION_COLUMNS, sessions),
        ):
            changes[path.name] = {
                "before": hashlib.sha256(original).hexdigest(),
                "after": encode_csv(columns, rows).decode("utf-8"),
            }

        # A pending redo can finish even if the app exits between CSV replacements.
        pending = {"session_number": self.finished_sessions, "changes": changes}
        atomic_write(self.redo_path, json.dumps(pending).encode("utf-8"))
        self._recover_redo()
        self._load()

    def _recover_redo(self):
        try:
            content = self.redo_path.read_bytes()
        except FileNotFoundError:
            return

        replacements = {}
        contents = {}
        try:
            state = json.loads(content)
            number = state["session_number"]
            if type(number) is not int or not 1 <= number <= len(SESSIONS):
                raise ValueError("Invalid session number in redo record.")
            if "changes" not in state:
                return
            changes = state["changes"]
            for path in (self.sample_path, self.session_path):
                change = changes[path.name]
                original = read_bytes(path)
                new_content = change["after"].encode("utf-8")
                contents[path] = new_content
                if original == new_content:
                    continue
                if hashlib.sha256(original).hexdigest() != change["before"]:
                    raise DatasetError(f"{path.name} changed during redo recovery.")
                replacements[path] = new_content
            samples = read_csv(
                self.sample_path, contents[self.sample_path], SAMPLE_COLUMNS
            )
            sessions = read_csv(
                self.session_path, contents[self.session_path], SESSION_COLUMNS
            )
            latest, grants = validate_sessions(sessions)
            validate_samples(samples, grants, latest)
        except (ValueError, AttributeError, KeyError, TypeError) as error:
            raise DatasetError(
                f"Could not recover the pending session redo. {error}"
            ) from error

        try:
            for path, new_content in replacements.items():
                atomic_write(path, new_content)
            # Keep the redo boundary to protect earlier sessions.
            committed = {"session_number": number}
            atomic_write(self.redo_path, json.dumps(committed).encode("utf-8"))
        except OSError as error:
            raise DatasetError(
                "Session redo is pending. Close programs using the CSVs and reload. "
                f"{error}"
            ) from error

    def _check_open(self, grant):
        self.verify_unchanged()
        latest_grant = self.sessions[-1] if self.sessions else None
        if not grant or latest_grant != grant or grant["closed_at"]:
            raise DatasetError("Participant consent is required for an open session.")

    def _save_sessions(self, rows):
        self.session_bytes = write_csv(
            self.session_path, self.session_bytes, SESSION_COLUMNS, rows
        )
        self.sessions = rows
        self.latest[int(rows[-1]["session_number"])] = rows[-1]

    def _save_samples(self, rows):
        self.sample_bytes = write_csv(
            self.sample_path, self.sample_bytes, SAMPLE_COLUMNS, rows
        )
        self.samples = rows
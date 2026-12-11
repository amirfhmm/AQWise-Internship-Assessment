from config import (
    CAPTURE_INTERVAL, FRAME_MAX_AGE, GESTURES, LABELS, SAMPLES_PER_GESTURE,
)
from dataset import DatasetError


# Capture controls
class Collection:
    def __init__(self, dataset, grant):
        self.dataset = dataset
        self.grant = grant
        self.label = None
        self.auto_since = None
        self.next_capture = None
        self.last_frame = None
        self.message = "Choose the sign you are about to perform."
        if self.complete:
            self.message = "Session target reached. Review your counts or finish."

    @property
    def counts(self):
        return self.dataset.counts(self.grant["session_id"])

    @property
    def complete(self):
        counts = self.counts
        return all(counts[label] == SAMPLES_PER_GESTURE for label in LABELS)

    def select(self, label):
        if self.label == label:
            return
        self.stop_auto()
        self.label = label
        self.message = "Hold the sign in view, then capture."

    def can_capture(self, coordinates):
        return (
            self.label is not None
            and self.counts[self.label] < SAMPLES_PER_GESTURE
            and coordinates is not None
        )

    def toggle_auto(self, coordinates, now):
        if self.auto_since is not None:
            self.stop_auto("Automatic capture paused.")
        elif self.can_capture(coordinates):
            self.auto_since = now
            self.next_capture = now + CAPTURE_INTERVAL
            self.message = "Make small, natural variations between captures."

    def stop_auto(self, message=None):
        if self.auto_since is not None and message:
            self.message = message
        self.auto_since = None
        self.next_capture = None

    def capture(self, coordinates, frame_time, now):
        if not self.can_capture(coordinates) or now - frame_time > FRAME_MAX_AGE:
            return
        if frame_time == self.last_frame:
            return

        try:
            self.dataset.add_sample(self.grant, self.label, coordinates)
        except (OSError, DatasetError) as error:
            self.stop_auto()
            self.message = f"Sample could not be saved. {error}"
            return

        self.last_frame = frame_time
        self.message = f"Saved {GESTURES[self.label][1]}."
        if self.complete:
            self.stop_auto()
            self.message = "Session target reached. Review your counts or finish."
        elif self.counts[self.label] == SAMPLES_PER_GESTURE:
            self.stop_auto()
            self.message += " Target reached. Choose an unfinished sign."
        elif self.auto_since is not None:
            self.next_capture = now + CAPTURE_INTERVAL

    def update_auto(self, coordinates, frame_time, last_hand_loss, now):
        if self.auto_since is None:
            return
        if not coordinates_available(coordinates, frame_time, now):
            self.stop_auto("Automatic capture paused. Bring your hand back into view.")
        elif last_hand_loss >= self.auto_since:
            self.stop_auto("Automatic capture paused when tracking was lost.")
        elif now >= self.next_capture:
            self.capture(coordinates, frame_time, now)

    def undo(self):
        self.stop_auto()
        try:
            label = self.dataset.undo(self.grant)
        except (OSError, DatasetError) as error:
            self.message = f"Undo failed. {error}"
            return

        self.message = (
            f"Removed the last saved {GESTURES[label][1]} sample."
            if label else "There are no samples to undo in this session."
        )


def coordinates_available(coordinates, frame_time, now):
    return coordinates is not None and now - frame_time <= FRAME_MAX_AGE
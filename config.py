from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
SESSION_REDO_FILE = ".session-redo.json"
MODEL_PATH = ROOT / "models" / "gesture_forest.pkl"
RESULT_PATH = ROOT / "results" / "evaluation.json"
DETECTOR_PATH = ROOT / "assets" / "hand_landmarker.task"

# Gestures and sessions
GESTURES = {
    "BIM_1": ("1", "BIM number 1", "Palm forward. Raise the index and fold the rest."),
    "BIM_2": ("2", "BIM number 2", "Palm forward. Raise the index and middle in a V."),
    "BIM_5": ("5", "BIM number 5", "Palm forward. Spread all five digits."),
}
LABELS = tuple(GESTURES)
BIM_CHART_URL = (
    "https://hq.moh.gov.my/bpkk/index.php/component/jdownloads/"
    "?Itemid=101&catid=24&id=1179&m=0&task=download.send#page=1"
)
BIM_VIDEO_URL = "https://www.youtube.com/watch?v=55iOA1jKsFs"

SESSIONS = (
    ("Baseline", "Use normal lighting and a comfortable distance and hand position."),
    ("Lighting variation", "Change the lighting while keeping your hand visible."),
    ("Distance variation", "Vary your distance and keep your whole hand in frame."),
    ("Position variation", "Move your hand to different positions within the frame."),
    ("Angle variation", "Vary the viewing angle slightly and keep the sign correct."),
)
RECORDING_CONDITIONS = {
    "Baseline": ("Ceiling light", "Natural daylight", "Desk lamp", "Mixed lighting"),
    "Lighting variation": (
        "Brighter lighting", "Dimmer lighting", "Different light direction",
    ),
    "Distance variation": ("Slightly closer", "Slightly further", "Mixed distances"),
    "Position variation": (
        "Horizontal variation", "Vertical variation", "Mixed positions",
    ),
    "Angle variation": (
        "Slight sideways tilt", "Slight forward/backward tilt", "Mixed angles",
    ),
}
UNSPECIFIED_CONDITION = "Other / Not specified"
SAMPLES_PER_GESTURE = 20
SAMPLES_PER_SESSION = SAMPLES_PER_GESTURE * len(GESTURES)
TOTAL_SAMPLES = SAMPLES_PER_SESSION * len(SESSIONS)
MIN_ASSESSMENT_SAMPLES = 50
LANDMARK_COUNT = 21
FEATURE_COLUMNS = tuple(
    f"{axis}{index}" for index in range(LANDMARK_COUNT) for axis in "xyz"
)

# Camera and model
CAMERA_INDEX = 0
CAPTURE_INTERVAL = 1.0
FRAME_MAX_AGE = 0.5
CONFIDENCE_THRESHOLD = 0.80
RANDOM_SEED = 42
MODEL_VERSION = 1
# BIM Studio

BIM Studio is a Windows desktop prototype for collecting labelled hand landmarks for
three static Malaysian Sign Language (BIM) signs. It supports the AQWise dataset
collection assessment and the optional real-time recognition challenge. Python and
Tkinter provide the desktop interface. OpenCV reads and mirrors the webcam, MediaPipe
tracks one hand, NumPy and Pandas prepare the data, and scikit-learn trains and evaluates
a Random Forest.

## Windows setup

1. Install **64-bit Python 3.12** from [Python.org](https://www.python.org/downloads/windows/).
   Keep the installer options for the Python launcher and Tcl/Tk enabled.
2. Open PowerShell in the project folder and run these commands.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   If PowerShell blocks activation, use the virtual environment directly with
   `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and
   `.\.venv\Scripts\python.exe main.py`.
3. Use PowerShell to download Google's official detector into `assets/hand_landmarker.task`.

   ```powershell
   Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile ".\assets\hand_landmarker.task"
   ```

   The bundle contains the landmark detector. The gesture classifier is created
   locally when you train on the active dataset. [Google Hand Landmarker documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)
4. Launch from the activated environment.

   ```powershell
   python main.py
   ```

   For webcam problems, close other camera apps and check **Settings → Privacy &
   security → Camera → Let desktop apps access your camera**. Camera index `0` is the
   default. Set `CAMERA_INDEX` in `config.py` if your webcam uses a different index.
   If OpenCV reports a missing DLL, install the
   [Microsoft Visual C++ x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

## Evaluate the supplied dataset

The repository includes the completed assessment dataset. It contains **300 samples**
across five recording sessions, with 100 samples each for BIM numbers 1, 2 and 5.

1. Complete the Windows setup and launch BIM Studio. Home should show **300 / 300 samples**.
2. Select **Train model**. The app evaluates the supplied dataset and saves a model for
   live recognition.
3. Select **Recognise gestures** on the results screen, or **Open recognition** on Home.
   Hold one of the three supported signs in view of the webcam.

## Collect a new dataset

To collect your own samples, choose **New Dataset** on Home and confirm. This action
appears once all five sessions are complete. BIM Studio verifies a copy of the samples,
consent records and any redo metadata before resetting the active collection to Session 1.
It also archives any existing model and evaluation. Each timestamped folder in `archives/`
contains `dataset/` and, when available, `models/` and `results/`. Open the folder in File
Explorer to review its contents.

If a reset is interrupted, keep the archive in place, close programs using the active
files and reload BIM Studio to finish the reset.

Confirm BIM numbers **1, 2 and 5** with AQWise before taking any samples. The app asks
you to acknowledge that confirmation at the start of a new dataset. Each time you
start or resume a session, read the session suggestion and obtain the participant’s
explicit consent before opening the camera. You can optionally select a recording
condition for that session. New sessions start with none selected. On resume, the
app selects the previously recorded option if available and keeps any older free-text
condition when you continue without choosing a new option.

1. Choose **Collect dataset**, select the sign being performed and keep the whole hand
   visible. MediaPipe tracks landmarks. The label comes from the sign you select.
2. Capture manually or turn on automatic capture, which saves about one sample per
   second while tracking is valid. Keep the sign correct and make small, natural
   adjustments between captures. Automatic capture pauses when tracking is lost,
   you switch signs, the target is reached, you undo or you leave the screen.
   Turn it on again when ready.
3. Capture 20 samples per sign in each session. Use **Undo** to remove the last saved
   sample in the current session, even if a different sign is selected. Review the
   counts at 60 samples, then choose **Finish session** and confirm. **Return to
   collection** keeps the samples and lets you undo a capture.
4. Work through baseline, lighting, distance, position and angle. Progress is saved
   across restarts. When resuming, use the same participant and recording condition.

Home offers **Redo session** for the latest finished session, including session 5,
until the next session starts. Confirming redo deletes that session’s samples and
consent records. Start the session again to grant fresh consent and collect under a
new session ID. If you had trained a model, train again after recollection.

| Shortcut | Action |
| --- | --- |
| `1`, `2`, `5` | Select the matching BIM sign |
| `Space` | Capture a sample |
| `A` | Toggle automatic capture |
| `U` | Undo the last capture in the active session |
| `Esc` | Cancel a confirmation or return home from collection, consent, results or recognition |
| `Q` | Exit the app |

## BIM references

The Ministry of Health chart shows BIM number 1 with the index finger raised, number
2 with the index and middle fingers raised in a V, and number 5 with all five digits
spread. All three are shown palm-forward. Use the published chart for the full pose.
The app includes short pose cues and links to the publisher's visuals.

- [Ministry of Health Malaysia, *Mari Belajar Bahasa Isyarat*, numbers chart](https://hq.moh.gov.my/bpkk/index.php/component/jdownloads/?Itemid=101&catid=24&id=1179&m=0&task=download.send#page=1)
- [Jabatan Penerangan Malaysia, *Mentari* 1/2021, page 26](https://dbook.penerangan.gov.my/dbook/dmdocuments/mentari_1_2021/files/downloads/mentari_1_2021.pdf#page=26)
- [Malaysian Federation of the Deaf, BIM number signs video](https://www.youtube.com/watch?v=55iOA1jKsFs)

The supplied *Mentari* PDF link can redirect to the publication portal. Use the
Ministry of Health chart or the MFD video if that happens. Gesture labels, pose cues,
capture targets and the session plan are in `config.py`. Confirm any changes before
starting a dataset.

## Dataset and privacy

| File | Contents |
| --- | --- |
| `dataset/gestures.csv` | One row per capture with sample, session and consent IDs, UTC timestamp, gesture label and 63 raw coordinates (`x0,y0,z0` through `x20,y20,z20`). |
| `dataset/sessions.csv` | One row per consent grant, with its UTC timestamp, session number and ID, anonymous participant ID, suggested condition, optional actual condition and the closure time on the final grant. |

Each resumed attempt receives its own consent record and keeps the original session
ID. A new dataset receives a fresh anonymous participant ID at its first consent
grant, and that ID links all five recordings. A decline starts no
camera and saves no consent record. Webcam frames stay in memory for the live
preview and tracking. The app writes captures immediately and blocks collection if the
dataset fails validation. Keep both CSVs together and close them in other programs during
collection. Recording conditions are metadata. After a redo, keep the app’s hidden
`.session-redo.json` file with the CSVs so an interrupted redo can recover and earlier
sessions stay protected. If a redo is interrupted, close any programs using the CSVs
and reload the dataset from Home. Back up the dataset before correcting an invalid CSV.

## Train and recognise

Training uses the active dataset after all five sessions are complete. Both training
and recognition subtract the wrist coordinates from all 21 landmarks, then divide by
the longest 3D distance from the wrist. This reduces sensitivity to position and hand size. The
original coordinates remain in the CSV, and only the 63 normalised coordinates are
used as model inputs.

Leave-One-Group-Out cross-validation uses `session_id` as the group. In each of five
folds, four complete sessions train a 150-tree Random Forest (seed 42) and the remaining
session supplies the test samples. The app reports the unweighted mean of the five fold
accuracies and each fold's accuracy. It pools the held-out predictions for class
precision, recall, F1 and the confusion matrix. The confusion matrix shows actual
classes as rows and predicted classes as columns. Macro averages give each class equal
weight.

The evaluation is written to `results/evaluation.json`. A separate final forest is
fitted on all samples and saved as `models/gesture_forest.pkl` for live recognition.
Recognition is blocked if either source CSV has changed since training. Use model
files produced locally by the app, since Python pickle requires trusted files.

Live recognition shows the predicted sign and highest class probability. The app
displays **Uncertain** below the threshold in `config.py` (0.80) and clears the
prediction when tracking is lost.

### Assessment results

The recorded evaluation on the supplied dataset achieved **97.0% mean held-out
accuracy** and **0.970 macro F1**. The position variation session scored **85.0%**,
and each of the other four sessions scored **100%**. These results measure performance
across recording sessions from one participant.

## Limits and possible next steps

- The workflow covers three static, one-hand signs and a single participant. Test
  with held-out participants in a future experiment to measure generalisation.
- Poor lighting, cropped fingers, handedness and larger orientation changes can
  affect results. Include deliberate variation during collection while preserving
  the correct sign.
- High Random Forest confidence can occur for an unfamiliar sign. A future evaluation
  could include examples outside the supported classes to measure that failure mode.

## Project files

| Path | Purpose |
| --- | --- |
| `main.py`, `ui.py` | Entry point, screens, preview and results layout |
| `config.py` | Gestures, targets, camera and model settings |
| `vision.py`, `collect.py` | Webcam and landmarks, capture and undo controls |
| `dataset.py`, `utils.py` | CSV validation, persistence and shared preprocessing |
| `dataset_archive.py` | Verified dataset archiving and recovery after an interrupted reset |
| `train.py` | Grouped evaluation, model storage and prediction |
| `dataset/` | Active CSVs containing the completed assessment dataset in a fresh checkout |
| `assets/`, `models/`, `results/` | Local detector, trained model and evaluation report |
| `archives/` | Timestamped copies of previously active datasets and their associated files |
| `ASSESSMENT_OUTLINES.md` | Two-minute demo and one-page summary outlines |

### Files generated locally

| Excluded from Git | How it is created |
| --- | --- |
| `.venv/` and `assets/hand_landmarker.task` | Create the virtual environment and download the detector during Windows setup. |
| `models/gesture_forest.pkl` and `results/evaluation.json` | Select **Train model** on a completed dataset. |
| `archives/` | Confirm **New Dataset**. |
| `dataset/.session-redo.json` and `dataset/.new-dataset.json` | The app manages these recovery files during a session redo or dataset reset. |

Git also ignores the app lock, Python bytecode, caches and temporary files. For the
assessment demo and summary, follow `ASSESSMENT_OUTLINES.md`.
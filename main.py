import tkinter as tk
import webbrowser
from queue import Empty, Queue
from threading import Thread
from time import monotonic
from tkinter import messagebox

from collect import Collection, coordinates_available
from config import (
    BIM_CHART_URL,
    BIM_VIDEO_URL,
    CONFIDENCE_THRESHOLD,
    FRAME_MAX_AGE,
    GESTURES,
    LABELS,
    MODEL_PATH,
    RECORDING_CONDITIONS,
    ROOT,
    SAMPLES_PER_GESTURE,
    SAMPLES_PER_SESSION,
    SESSIONS,
    TOTAL_SAMPLES,
    UNSPECIFIED_CONDITION,
)
from dataset import Dataset, DatasetError
from ui import (
    AMBER, BACKGROUND, BLUE, GREEN, MINT, MUTED, NAVY, PALE, PANEL, SOFT_BLUE,
    Preview, button, confirm_action, frame, label, panel, progress_bar,
    set_enabled, setup_theme, show_results,
)
from utils import workspace_lock
from vision import CameraStream


NO_CONDITION_SELECTED = "__no_condition_selected__"


# Application and navigation
class Application:
    def __init__(self, root):
        self.root = root
        root.title("BIM Studio · Malaysian Sign Language")
        root.geometry("1120x750")
        root.minsize(940, 680)
        root.configure(bg=BACKGROUND)
        root.protocol("WM_DELETE_WINDOW", self.exit)
        root.bind("<KeyPress>", self.key_pressed)
        root.bind("<KeyRelease>", self.key_released)
        root.bind("<FocusOut>", self.check_focus)
        setup_theme(root)

        self.page = None
        self.screen = None
        self.camera = None
        self.camera_pending = False
        self.collection = None
        self.keys_down = set()
        self.training_updates = Queue()
        self.home()
        root.after(30, self.tick)

    def new_page(self, screen, title, subtitle=""):
        self.stop_camera()
        if self.page is not None:
            self.page.destroy()
        self.screen = screen
        self.page = frame(self.root)
        self.page.pack(fill="both", expand=True)

        navigation = frame(self.page, NAVY)
        navigation.pack(fill="x")
        label(navigation, "BIM Studio", 15, PANEL, True).pack(
            side="left", padx=24, pady=12
        )
        button(navigation, "Exit  ·  Q", self.exit).pack(side="right", padx=(8, 24))
        if screen not in ("home", "training"):
            button(navigation, "Home  ·  Esc", self.home).pack(side="right")

        self.body = frame(self.page)
        self.body.pack(fill="both", expand=True, padx=26, pady=(17, 16))
        label(self.body, title, 25, bold=True).pack(anchor="w")
        if subtitle:
            label(self.body, subtitle, 11, MUTED).pack(anchor="w", pady=(3, 13))

    def home(self, notice=""):
        self.stop_camera()
        self.collection = None
        self.model = None
        self.dataset = None
        status = "No trained model"
        try:
            self.dataset = Dataset()
            if MODEL_PATH.is_file():
                from train import load_model

                self.model, status = load_model(self.dataset)
        except (OSError, DatasetError, ImportError) as error:
            notice = f"Could not load project files. {error}"
            status = "Model unavailable"

        self.new_page(
            "home", "Malaysian Sign Language", "BIM gesture collection and recognition"
        )
        total = len(self.dataset.samples) if self.dataset else 0
        finished = self.dataset.finished_sessions if self.dataset else 0
        completed = self.dataset is not None and self.dataset.complete

        summary = frame(self.body, NAVY)
        summary.pack(fill="x", pady=(3, 18))
        summary.columnconfigure(0, weight=3)
        summary.columnconfigure(1, weight=2)
        samples = frame(summary, NAVY)
        samples.grid(row=0, column=0, sticky="ew", padx=22, pady=17)
        label(samples, "DATASET PROGRESS", 10, PALE, True).pack(anchor="w")
        label(samples, f"{total} / {TOTAL_SAMPLES} samples", 24, PANEL, True).pack(
            anchor="w", pady=(5, 8)
        )
        progress_bar(samples, TOTAL_SAMPLES, total, dark=True).pack(fill="x")
        totals = self.dataset.counts() if self.dataset else {}
        target = SAMPLES_PER_GESTURE * len(SESSIONS)
        breakdown = "     ·     ".join(
            f"BIM {GESTURES[code][0]}   {totals.get(code, 0)} / {target}"
            for code in LABELS
        )
        label(samples, breakdown, 10, PALE).pack(anchor="w", pady=(8, 0))
        model = frame(summary, NAVY)
        model.grid(row=0, column=1, sticky="nw", padx=20, pady=17)
        label(model, "MODEL STATUS", 10, PALE, True).pack(anchor="w")
        label(model, status, 16, MINT, True).pack(anchor="w", pady=(7, 4))
        session_status = f"{finished} of {len(SESSIONS)} recording sessions finished"
        label(model, session_status, 10, PALE).pack(anchor="w")

        ready_to_collect = self.dataset is not None and not completed
        if ready_to_collect:
            number = self.dataset.next_number
            action = "Resume" if number in self.dataset.latest else "Start"
            collect_text = f"{action} session {number}"
        else:
            collect_text = "Collection complete" if completed else "Dataset unavailable"

        steps = frame(self.body)
        steps.pack(fill="x")
        self.step_card(
            steps, 0, "Collect dataset", "Save labelled landmarks in guided sessions.",
            collect_text, self.consent, ready_to_collect, primary=True,
        )
        self.step_card(
            steps, 1, "Train model", "Evaluate a Random Forest on held-out sessions.",
            "Train model" if completed else "Finish collection first",
            self.start_training, completed,
        )
        self.step_card(
            steps, 2, "Recognise gestures", "See live predictions for the BIM signs.",
            "Open recognition" if self.model else "Train a model first", self.recognise,
            self.model is not None,
        )

        secondary = frame(self.body)
        if self.model:
            button(
                secondary, "View latest evaluation",
                lambda: self.evaluation(self.model["report"]),
                padding=5,
            ).pack(side="left", padx=(0, 8))
        redoable = self.dataset.redoable_session if self.dataset else None
        if redoable:
            number = redoable["session_number"]
            text = f"Redo session {number}"
            button(secondary, text, self.redo_session, padding=5).pack(
                side="left", padx=(0, 8)
            )
        if completed:
            button(secondary, "New Dataset", self.new_dataset, padding=5).pack(side="left")
        if secondary.winfo_children():
            secondary.pack(fill="x", pady=(12, 0))
        if notice:
            label(self.body, notice, 10, AMBER, wrap=800).pack(anchor="w", pady=(15, 0))
        if self.dataset is None:
            button(self.body, "Reload dataset", self.home).pack(anchor="w", pady=(8, 0))

    def step_card(self, parent, column, title, description, action, command, enabled,
                    primary=False):
        parent.columnconfigure(column, weight=1, uniform="steps")
        card = panel(parent)
        card.grid(
            row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 0)
        )
        label(card, title, 16, bold=True).pack(anchor="w", padx=16, pady=(15, 5))
        label(card, description, 10, MUTED, wrap=205).pack(
            anchor="w", padx=16, pady=(0, 14)
        )
        action_button = button(card, action, command, primary=primary and enabled)
        action_button.pack(side="bottom", anchor="w", padx=16, pady=(0, 15))
        set_enabled(action_button, enabled)

    def new_dataset(self):
        if self.dataset is None or not self.dataset.complete:
            return

        message = (
            "The current dataset and its session records will be archived along "
            "with any trained model and evaluation results. All collected data "
            "will be preserved. The new collection will begin at Session 1."
        )
        if not confirm_action(
            self.root, "New Dataset", message, "Cancel", "Create New Dataset"
        ):
            return

        try:
            archive = self.dataset.start_new_dataset()
        except (DatasetError, OSError) as error:
            self.home(f"New dataset setup was interrupted. {error}")
            return
        self.home(f"Previous dataset saved in archives/{archive.name}.")

    # Session briefing and consent
    def consent(self):
        number = self.dataset.next_number
        condition, instruction = SESSIONS[number - 1]
        resumed = self.dataset.latest.get(number)
        action = "Resume collection" if resumed else "Start collection"
        title = f"Session {number} of {len(SESSIONS)} · {condition}"
        self.new_page("consent", title, instruction)

        card = panel(self.body)
        card.pack(fill="x")
        inside = frame(card, PANEL)
        inside.pack(fill="x", padx=20, pady=14)
        if resumed:
            count = sum(self.dataset.counts(resumed["session_id"]).values())
            progress = f"{count} / {SAMPLES_PER_SESSION} samples already saved"
            label(inside, progress, 11, GREEN, True).pack(anchor="w", pady=(0, 6))

        label(inside, "Participant consent", 16, bold=True).pack(anchor="w")
        statements = (
            "The webcam is used for live hand detection.",
            "Only landmarks, gesture labels and session metadata are saved. "
            "No photos or video are recorded.",
            "The data will be used for gesture recognition research, model training, "
            "evaluation and the AQWise internship assessment.",
            "Participation is voluntary. You can stop at any time.",
        )
        for statement in statements:
            label(inside, statement, 11, MUTED, wrap=790).pack(anchor="w", pady=(4, 0))

        previous_condition = resumed["actual_condition"] if resumed else ""
        selected_condition = self.condition_options(
            inside, condition, previous_condition
        )

        agreed = tk.BooleanVar(value=False)
        confirmed = tk.BooleanVar(value=bool(self.dataset.sessions))

        def update_button():
            set_enabled(start, agreed.get() and confirmed.get())

        if not confirmed.get():
            reference = frame(inside, PANEL)
            reference.pack(anchor="w", pady=(10, 2))
            proposed = "Proposed BIM numbers " + ", ".join(
                details[0] for details in GESTURES.values()
            )
            label(reference, proposed, 10, MUTED).pack(side="left")
            button(reference, "Ministry of Health chart", self.open_chart).pack(
                side="left", padx=(12, 0)
            )
            button(reference, "MFD video", self.open_video_reference).pack(
                side="left", padx=6
            )
            self.checkbox(inside, "AQWise has confirmed the selected gestures.",
                          confirmed, update_button)

        self.checkbox(inside, "I consent to participate under the terms above.",
                      agreed, update_button)
        actions = frame(self.body)
        actions.pack(fill="x", pady=12)
        start = button(actions, action, lambda: self.begin_collection(
            agreed.get(), confirmed.get(), selected_condition.get()
        ), primary=True)
        start.pack(side="left")
        button(actions, "Decline and return", self.home).pack(side="left", padx=10)
        self.consent_feedback = label(actions, "", 10, AMBER, wrap=430)
        self.consent_feedback.pack(side="left")
        update_button()

    def condition_options(self, parent, session, previous_condition):
        title = "Actual recording conditions (optional)"
        label(parent, title, 10, bold=True).pack(anchor="w", pady=(12, 4))
        if previous_condition:
            label(parent, f"Previously recorded: {previous_condition}", 10, MUTED,
                    wrap=750).pack(anchor="w", pady=(0, 3))

        options = (*RECORDING_CONDITIONS[session], UNSPECIFIED_CONDITION)
        initial = NO_CONDITION_SELECTED
        if previous_condition in options:
            initial = previous_condition
        selection = tk.StringVar(master=parent, value=initial)
        choices = frame(parent, PANEL)
        choices.pack(anchor="w")
        for index, option in enumerate(options):
            tk.Radiobutton(
                choices, text=option, value=option, variable=selection,
                font=("Segoe UI", 10), fg=NAVY, bg=PANEL, activebackground=PANEL,
                selectcolor=PANEL, bd=0, padx=0, pady=2,
            ).grid(row=index // 3, column=index % 3, sticky="w", padx=(0, 18))

        return selection

    def checkbox(self, parent, text, variable, command):
        tk.Checkbutton(
            parent, text=text, variable=variable, command=command,
            font=("Segoe UI", 11), bg=PANEL, activebackground=PANEL,
            fg=NAVY, selectcolor=PANEL, bd=0, padx=0, pady=2,
        ).pack(anchor="w", pady=(6, 0))

    def begin_collection(self, agreed, confirmed, condition):
        if not agreed or not confirmed:
            return
        if condition == NO_CONDITION_SELECTED:
            condition = ""
        try:
            grant = self.dataset.grant_consent(agreed, condition)
        except (OSError, DatasetError) as error:
            self.consent_feedback.configure(text=f"Consent could not be saved. {error}")
            return

        self.collection = Collection(self.dataset, grant)
        number = int(grant["session_number"])
        session_name = SESSIONS[number - 1][0]
        title = f"Session {number} of {len(SESSIONS)} · {session_name}"
        instruction = (
            "Keep the sign correct and make small, natural adjustments "
            "between captures."
        )
        self.new_page("collect", title, instruction)
        self.video_layout()
        self.collection_controls()
        self.start_camera()

    @staticmethod
    def open_chart():
        webbrowser.open(BIM_CHART_URL)

    @staticmethod
    def open_video_reference():
        webbrowser.open(BIM_VIDEO_URL)

    # Collection and recognition views
    def video_layout(self):
        content = frame(self.body)
        self.video_content = content
        content.pack(fill="both", expand=True)
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=1)

        video = panel(content)
        video.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        headline = frame(video, PANEL)
        headline.pack(fill="x", padx=12, pady=8)
        label(headline, "Live camera", 12, bold=True).pack(side="left")
        self.camera_status = label(headline, "Starting…", 10, MUTED)
        self.camera_status.pack(side="right")
        self.preview = Preview(video)
        self.preview.canvas.pack(fill="both", expand=True, padx=9, pady=(0, 9))
        self.preview.show_message("Starting the webcam…")
        self.retry = button(video, "Retry webcam", self.start_camera)

        side = panel(content)
        side.grid(row=0, column=1, sticky="nsew")
        self.sidebar = frame(side, PANEL)
        self.sidebar.pack(fill="both", expand=True, padx=13, pady=11)
        self.shown_frame = None
        self.last_prediction = 0.0

    def collection_controls(self):
        side = self.sidebar
        label(side, "Select a gesture", 13, bold=True).pack(anchor="w")
        self.gesture_buttons = {}
        for code, (key, name, _hint) in GESTURES.items():
            control = button(
                side, "", lambda chosen=code: self.collection.select(chosen),
                anchor="w", width=28, padding=5,
            )
            control.pack(fill="x", pady=(5, 0))
            self.gesture_buttons[code] = control

        self.hint = label(
            side, "Your selection is saved with each capture.", 10, MUTED,
            wrap=255, height=2,
        )
        self.hint.pack(anchor="w", pady=(8, 0))
        button(side, "Open BIM chart", self.open_chart, padding=4).pack(
            anchor="w", pady=(3, 7)
        )
        self.session_total = label(side, "", 11, bold=True)
        self.session_total.pack(fill="x")
        self.session_bar = progress_bar(side, SAMPLES_PER_SESSION)
        self.session_bar.pack(fill="x", pady=(4, 7))
        self.overall_total = label(side, "", 10, MUTED)
        self.overall_total.pack(fill="x")
        self.overall_bar = progress_bar(side, TOTAL_SAMPLES)
        self.overall_bar.pack(fill="x", pady=(4, 9))

        self.capture_button = button(
            side, "Capture  ·  Space", self.manual_capture, primary=True, padding=6
        )
        self.capture_button.pack(fill="x")
        controls = frame(side, PANEL)
        self.capture_options = controls
        controls.pack(fill="x", pady=(5, 0))
        self.auto_button = button(
            controls, "Auto off  ·  A", self.toggle_auto, padding=6
        )
        self.auto_button.pack(side="left", fill="x", expand=True)
        button(controls, "Undo  ·  U", self.collection.undo, padding=6).pack(
            side="right", padx=(5, 0)
        )
        self.finish_button = button(
            side, "Finish session", self.finish_session, primary=True, padding=6
        )
        self.feedback = label(self.body, "", 11, MUTED, wrap=835)
        self.feedback.pack(
            side="bottom", fill="x", pady=(6, 0), before=self.video_content
        )
        self.refresh_collection(None)

    def refresh_collection(self, coordinates):
        collection = self.collection
        counts = collection.counts
        for code, control in self.gesture_buttons.items():
            key, name, _hint = GESTURES[code]
            selected = collection.label == code
            control.configure(
                text=f"{key}    {name}      {counts[code]} / {SAMPLES_PER_GESTURE}",
                bg=BLUE if selected else SOFT_BLUE, fg=PANEL if selected else NAVY,
                activebackground=BLUE if selected else PALE,
                activeforeground=PANEL if selected else NAVY,
            )

        if collection.label:
            self.hint.configure(text=GESTURES[collection.label][2])
        saved = sum(counts.values())
        total = len(self.dataset.samples)
        self.session_total.configure(text=f"Session · {saved} / {SAMPLES_PER_SESSION}")
        self.session_bar.configure(value=saved)
        overall = f"Overall · {total} / {TOTAL_SAMPLES} samples"
        self.overall_total.configure(text=overall)
        self.overall_bar.configure(value=total)

        automatic = collection.auto_since is not None
        can_capture = collection.can_capture(coordinates)
        auto_label = "Auto on  ·  A" if automatic else "Auto off  ·  A"
        self.auto_button.configure(text=auto_label)
        set_enabled(self.auto_button, automatic or can_capture)
        set_enabled(self.capture_button, can_capture and not automatic)
        complete = collection.complete
        feedback_color = GREEN if complete else MUTED
        self.feedback.configure(text=collection.message, fg=feedback_color)
        if complete and not self.finish_button.winfo_manager():
            self.capture_button.pack_forget()
            self.finish_button.pack(fill="x", before=self.capture_options)
        if not complete and self.finish_button.winfo_manager():
            self.finish_button.pack_forget()
            self.capture_button.pack(fill="x", before=self.capture_options)

    def finish_session(self):
        self.collection.stop_auto()
        grant = self.collection.grant
        title = f"Finish session {grant['session_number']}"
        counts = self.collection.counts
        breakdown = "\n".join(f"{GESTURES[code][1]}: {counts[code]}" for code in LABELS)
        total = sum(counts.values())
        session_name = grant["suggested_condition"]
        message = f"{session_name}\n\n{breakdown}\nTotal samples: {total}"
        if not confirm_action(
            self.root, title, message, "Return to collection", "Finish session"
        ):
            return

        try:
            self.dataset.finish_session(grant)
        except (OSError, DatasetError) as error:
            self.collection.message = f"Session could not be closed. {error}"
            return

        if self.dataset.complete:
            self.home("Dataset complete. You can now train the model.")
        else:
            self.home(f"Session {self.dataset.finished_sessions} finished and saved.")

    def redo_session(self):
        session = self.dataset.redoable_session
        if session is None:
            return

        number = session["session_number"]
        session_id = session["session_id"]
        count = sum(self.dataset.counts(session_id).values())
        title = f"Redo session {number}"
        message = (
            f"{session['suggested_condition']}\n\n"
            f"All {count} samples from this session will be deleted. "
            "You will need to collect them again."
        )
        if not confirm_action(
            self.root, title, message, "Cancel", f"Delete {count} samples",
            destructive=True,
        ):
            return

        try:
            self.dataset.redo_latest_session(session_id)
        except (OSError, DatasetError) as error:
            self.home(f"Session redo was interrupted. {error}")
            return

        self.home(f"Session {number} cleared. Start it again to recollect its samples.")

    def recognise(self):
        from train import load_model, predict

        try:
            dataset = Dataset()
            model, status = load_model(dataset)
        except (OSError, DatasetError) as error:
            self.home(str(error))
            return
        if model is None:
            self.home(status)
            return

        self.classifier = model["classifier"]
        self.predict = predict
        self.new_page(
            "recognise", "Recognise gestures", "Hold a trained BIM sign in view."
        )
        self.video_layout()
        label(self.sidebar, "PREDICTION", 10, MUTED, True).pack(anchor="w")
        self.prediction = label(
            self.sidebar, "Waiting for a hand", 19, bold=True, width=19
        )
        self.prediction.pack(anchor="w", pady=(6, 10))
        self.confidence = label(self.sidebar, "", 11, MUTED)
        self.confidence.pack(anchor="w")
        self.confidence_bar = progress_bar(self.sidebar, 1.0)
        self.confidence_bar.pack(fill="x", pady=(6, 12))
        threshold = f"Uncertain below {CONFIDENCE_THRESHOLD:.0%} model confidence."
        label(self.sidebar, threshold, 10, MUTED, wrap=230).pack(anchor="w")
        self.start_camera()

    # Webcam and shortcuts
    def start_camera(self):
        self.retry.pack_forget()
        self.preview.show_message("Starting the webcam…")
        self.shown_frame = None
        if self.camera and self.camera.worker.is_alive():
            self.camera_pending = True
        else:
            self.camera = CameraStream()
            self.camera_pending = False

    def stop_camera(self):
        if self.collection:
            self.collection.stop_auto()
        if self.camera:
            self.camera.stop()
        self.camera_pending = False

    def current_hand(self, now):
        latest = self.camera.latest if self.camera and not self.camera_pending else None
        if not latest or self.camera.error:
            return None, 0.0
        if not coordinates_available(latest.coordinates, latest.timestamp, now):
            return None, latest.timestamp
        return latest.coordinates, latest.timestamp

    def manual_capture(self):
        now = monotonic()
        if self.collection.auto_since is None:
            coordinates, timestamp = self.current_hand(now)
            self.collection.capture(coordinates, timestamp, now)

    def toggle_auto(self):
        now = monotonic()
        coordinates, _timestamp = self.current_hand(now)
        self.collection.toggle_auto(coordinates, now)

    def update_video(self):
        if self.camera_pending and not self.camera.worker.is_alive():
            self.start_camera()
        latest = self.camera.latest if self.camera and not self.camera_pending else None
        error = self.camera.error if not self.camera_pending else None
        now = monotonic()
        timestamp = latest.timestamp if latest else 0.0
        coordinates = None
        if latest and not error and coordinates_available(
            latest.coordinates, timestamp, now
        ):
            coordinates = latest.coordinates
        if error:
            self.preview.show_message(error)
            self.camera_status.configure(text="Webcam unavailable", fg=AMBER)
            if not self.retry.winfo_manager():
                self.retry.pack(anchor="center", pady=(0, 9))
        elif latest and latest.rgb is not None and now - timestamp <= FRAME_MAX_AGE:
            if self.shown_frame is not latest:
                self.preview.show_frame(latest.rgb)
                self.shown_frame = latest
            status = "Hand detected" if coordinates is not None else "No hand in view"
            self.camera_status.configure(text=f"{status}    {latest.fps:.0f} FPS",
                                         fg=GREEN if coordinates is not None else MUTED)
        elif latest:
            self.preview.show_message("Waiting for webcam frames…")
            self.camera_status.configure(text="Waiting for frames", fg=MUTED)
        else:
            self.camera_status.configure(text="Starting webcam…", fg=MUTED)

        last_loss = latest.last_hand_loss if latest else 0.0
        if self.screen == "collect":
            self.collection.update_auto(coordinates, timestamp, last_loss, now)
            self.refresh_collection(coordinates)
        else:
            self.update_prediction(coordinates, last_loss, now)

    def update_prediction(self, coordinates, last_loss, now):
        if coordinates is None or last_loss > self.last_prediction:
            self.prediction.configure(text="Waiting for a hand", fg=NAVY)
            self.confidence.configure(text="")
            self.confidence_bar.configure(value=0)
        if coordinates is None or now - self.last_prediction < 0.12:
            return

        self.last_prediction = now
        try:
            code, confidence = self.predict(self.classifier, coordinates)
        except (ValueError, RuntimeError) as error:
            self.prediction.configure(text="Prediction unavailable", fg=AMBER)
            self.confidence.configure(text=str(error), wraplength=230)
            self.confidence_bar.configure(value=0)
            return

        certain = confidence >= CONFIDENCE_THRESHOLD
        name = GESTURES[code][1] if certain else "Uncertain"
        self.prediction.configure(text=name, fg=GREEN if certain else AMBER)
        self.confidence.configure(text=f"Model confidence  {confidence:.0%}")
        self.confidence_bar.configure(value=confidence)

    def check_focus(self, _event):
        self.root.after_idle(self.clear_keys_if_unfocused)

    def clear_keys_if_unfocused(self):
        if self.root.focus_displayof() is None:
            self.keys_down.clear()

    def key_pressed(self, event):
        key = event.keysym.lower()
        if key == "escape" and self.screen not in ("home", "training"):
            self.home()
            return "break"
        if key == "q":
            self.exit()
            return "break"
        if self.screen != "collect" or key in self.keys_down:
            return None

        self.keys_down.add(key)
        gestures_by_key = {settings[0]: code for code, settings in GESTURES.items()}
        if key in gestures_by_key:
            self.collection.select(gestures_by_key[key])
        elif key == "space" and not isinstance(event.widget, tk.Button):
            self.manual_capture()
        elif key == "a":
            self.toggle_auto()
        elif key == "u":
            self.collection.undo()
        return None

    def key_released(self, event):
        self.keys_down.discard(event.keysym.lower())

    # Training and evaluation
    def start_training(self):
        try:
            dataset = Dataset()
        except (OSError, DatasetError) as error:
            self.home(str(error))
            return
        if not dataset.complete:
            self.home("Finish the collection sessions before training.")
            return

        self.new_page("training", "Train model", "Leave-one-session-out evaluation")
        card = panel(self.body)
        card.pack(fill="x", pady=8)
        self.training_status = label(card, "Validating the dataset…", 14, bold=True)
        self.training_status.pack(anchor="w", padx=18, pady=(14, 10))
        self.training_bar = progress_bar(card, len(SESSIONS) + 1)
        self.training_bar.pack(fill="x", padx=18, pady=(0, 17))
        Thread(target=self.train_in_background, args=(dataset,), daemon=True).start()

    def train_in_background(self, dataset):
        try:
            from train import train_model

            def progress(message, completed):
                self.training_updates.put(("progress", (message, completed)))

            report = train_model(dataset, progress)
            self.training_updates.put(("done", report))
        except Exception as error:
            self.training_updates.put(("error", str(error)))

    def evaluation(self, report):
        self.new_page(
            "results", "Model evaluation", "Leave-one-session-out cross-validation"
        )
        show_results(self.body, report, self.recognise)

    def check_training(self):
        while True:
            try:
                event, payload = self.training_updates.get_nowait()
            except Empty:
                return

            if event == "progress":
                message, completed = payload
                self.training_status.configure(text=message)
                self.training_bar.configure(value=completed)
            elif event == "done":
                self.evaluation(payload)
            elif event == "error":
                self.home(f"Training failed. {payload}")

    def tick(self):
        if self.screen in ("collect", "recognise"):
            self.update_video()
        elif self.screen == "training":
            self.check_training()
        self.root.after(30, self.tick)

    def exit(self):
        self.stop_camera()
        if self.camera and self.camera.worker.is_alive():
            self.camera.worker.join(timeout=0.5)
        self.root.destroy()


# Entry point
def main():
    root = tk.Tk()
    try:
        with workspace_lock(ROOT / ".app.lock"):
            Application(root)
            root.mainloop()
    except OSError as error:
        root.withdraw()
        messagebox.showerror(
            "BIM Studio", "Cannot open this project. Close any other BIM Studio "
            f"window and check folder access.\n\n{error}",
        )
        root.destroy()


if __name__ == "__main__":
    main()
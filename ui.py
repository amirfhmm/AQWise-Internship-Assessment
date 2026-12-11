import tkinter as tk
from tkinter import ttk

import cv2

from config import GESTURES, LABELS


# Palette and shared widgets
BACKGROUND = "#F0F4F8"
PANEL = "#FFFFFF"
INK = "#14263D"
MUTED = "#495E76"
NAVY = "#11243A"
BLUE = "#1455CF"
SOFT_BLUE = "#E7EFFF"
PALE = "#D0DDF1"
BORDER = "#D7E1ED"
GREEN = "#08654D"
MINT = "#8BE8CB"
AMBER = "#8A4800"
VIDEO_BG = "#101C2C"


def frame(parent, background=BACKGROUND):
    return tk.Frame(parent, bg=background)


def panel(parent):
    return tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)


def label(parent, text="", size=11, color=INK, bold=False, wrap=0, **options):
    font = ("Segoe UI", size, "bold" if bold else "normal")
    return tk.Label(
        parent, text=text, font=font, bg=parent.cget("bg"), fg=color, anchor="w",
        justify="left", wraplength=wrap, **options,
    )


def button(parent, text, command, primary=False, padding=9, **options):
    background = BLUE if primary else SOFT_BLUE
    foreground = PANEL if primary else INK
    control = tk.Button(
        parent, text=text, command=command, font=("Segoe UI", 10, "bold"),
        bg=background, fg=foreground, activebackground="#1147AA" if primary else PALE,
        activeforeground=foreground, disabledforeground="#526781", relief="flat",
        bd=0, padx=16, pady=padding, cursor="hand2", highlightthickness=1,
        highlightbackground=background, highlightcolor=BLUE, **options,
    )
    control.enabled_background = background
    return control


def set_enabled(widget, enabled):
    background = widget.enabled_background if enabled else "#E8EDF4"
    widget.configure(
        state="normal" if enabled else "disabled", bg=background,
        highlightbackground=background, cursor="hand2" if enabled else "arrow",
    )


def confirm_action(
    parent, title, message, cancel_text, confirm_text, destructive=False
):
    dialog = tk.Toplevel(parent, bg=PANEL)
    dialog.title(title)
    dialog.transient(parent)
    dialog.resizable(False, False)
    confirmed = False

    def confirm():
        nonlocal confirmed
        confirmed = True
        dialog.destroy()

    content = frame(dialog, PANEL)
    content.pack(padx=24, pady=20)
    color = AMBER if destructive else INK
    label(content, title, 16, color, bold=True).pack(anchor="w")
    label(content, message, 11, MUTED, wrap=400).pack(anchor="w", pady=(8, 16))
    actions = frame(content, PANEL)
    actions.pack(fill="x")
    action = button(actions, confirm_text, confirm, primary=not destructive)
    if destructive:
        action.configure(fg=AMBER, activeforeground=AMBER)
    action.pack(side="right")
    cancel = button(actions, cancel_text, dialog.destroy)
    cancel.pack(side="right", padx=(0, 8))

    dialog.bind("<Escape>", lambda _event: dialog.destroy())
    dialog.update_idletasks()
    x = parent.winfo_rootx() + (parent.winfo_width() - dialog.winfo_width()) // 2
    y = parent.winfo_rooty() + (parent.winfo_height() - dialog.winfo_height()) // 2
    dialog.geometry(f"{x:+d}{y:+d}")
    dialog.grab_set()
    cancel.focus_set()
    parent.wait_window(dialog)
    return confirmed


def setup_theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    for name, track, fill in (
        ("Studio", SOFT_BLUE, BLUE), ("Dark", "#304762", MINT),
    ):
        style.configure(
            f"{name}.Horizontal.TProgressbar", troughcolor=track, background=fill,
            bordercolor=track, lightcolor=fill, darkcolor=fill, thickness=8,
        )


def progress_bar(parent, maximum, value=0, dark=False):
    theme = "Dark" if dark else "Studio"
    return ttk.Progressbar(
        parent, maximum=maximum, value=value, mode="determinate",
        style=f"{theme}.Horizontal.TProgressbar",
    )


# Camera preview
class Preview:
    def __init__(self, parent):
        self.canvas = tk.Canvas(parent, bg=VIDEO_BG, highlightthickness=0, bd=0)
        self.image_item = self.canvas.create_image(0, 0)
        self.message_item = self.canvas.create_text(
            0, 0, fill="#C1D2E8", font=("Segoe UI", 12), justify="center"
        )
        self.photo = None
        self.message = ""
        self.canvas.bind("<Configure>", self._center)

    def _center(self, _event=None):
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        for item in (self.image_item, self.message_item):
            self.canvas.coords(item, width // 2, height // 2)
        self.canvas.itemconfigure(self.message_item, width=max(120, width - 70))

    def show_message(self, message):
        if self.message != message or self.photo is not None:
            self.canvas.itemconfigure(self.image_item, image="")
            self.photo = None
            self.canvas.itemconfigure(self.message_item, text=message)
            self.message = message

    def show_frame(self, rgb):
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width < 2 or height < 2:
            return

        source_height, source_width = rgb.shape[:2]
        scale = min(width / source_width, height / source_height)
        image_width = max(1, int(source_width * scale))
        image_height = max(1, int(source_height * scale))
        resized = cv2.resize(
            rgb, (image_width, image_height), interpolation=cv2.INTER_LINEAR
        )
        header = f"P6\n{image_width} {image_height}\n255\n".encode("ascii")
        self.photo = tk.PhotoImage(data=header + resized.tobytes(), format="PPM")
        self.canvas.itemconfigure(self.image_item, image=self.photo)
        self.canvas.itemconfigure(self.message_item, text="")
        self.message = ""


# Evaluation display
def show_results(body, report, recognise):
    summary = frame(body, NAVY)
    summary.pack(fill="x", pady=(0, 16))
    metrics = (
        (f"{report['mean_accuracy']:.1%}", "Mean held-out accuracy"),
        (str(report["sample_count"]), "Landmark samples"),
        (str(report["session_count"]), "Held-out sessions"),
    )
    for column, (value, title) in enumerate(metrics):
        summary.columnconfigure(column, weight=1, uniform="metrics")
        item = frame(summary, NAVY)
        item.grid(row=0, column=column, sticky="ew", padx=22, pady=12)
        label(item, value, 25, MINT, True).pack(anchor="w")
        label(item, title, 10, PALE).pack(anchor="w")

    tables = frame(body)
    tables.pack(fill="x")
    tables.columnconfigure(0, weight=1, uniform="tables")
    tables.columnconfigure(1, weight=1, uniform="tables")

    sessions = panel(tables)
    sessions.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 12))
    label(sessions, "Accuracy by held-out session", 13, bold=True).pack(
        anchor="w", padx=14, pady=(10, 4)
    )
    fold_rows = [
        (f"{fold['session_number']}  {fold['suggested_condition']}",
         f"{fold['accuracy']:.1%}")
        for fold in report["held_out_sessions"]
    ]
    result_table(sessions, ("Session", "Accuracy"), fold_rows)

    scores = panel(tables)
    scores.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=(0, 12))
    label(scores, "Classification scores", 13, bold=True).pack(
        anchor="w", padx=14, pady=(10, 4)
    )
    metrics = report["classification_report"]
    score_rows = []
    for key, title in [(code, f"BIM {GESTURES[code][0]}") for code in LABELS] + [
        ("macro avg", "Macro average")
    ]:
        row = metrics[key]
        score_rows.append((title, *(f"{row[item]:.2f}" for item in (
            "precision", "recall", "f1-score"
        ))))
    result_table(scores, ("Gesture", "Precision", "Recall", "F1"), score_rows)

    matrix = panel(tables)
    matrix.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
    label(matrix, "Confusion matrix", 13, bold=True).pack(
        anchor="w", padx=14, pady=(10, 4)
    )
    names = [f"BIM {GESTURES[code][0]}" for code in report["confusion_matrix_labels"]]
    matrix_rows = [
        (name, *counts) for name, counts in zip(names, report["confusion_matrix"])
    ]
    result_table(matrix, ("Actual / predicted", *names), matrix_rows)

    explanation = panel(tables)
    explanation.grid(row=1, column=1, sticky="nsew", padx=(8, 0))
    label(explanation, "How to read the results", 13, bold=True).pack(
        anchor="w", padx=14, pady=(10, 5)
    )
    label(
        explanation,
        "Each fold tests one session held out from training. Scores and matrix pool "
        "the held-out predictions. The live model uses all samples. Performance on "
        "new participants is unknown.",
        10, MUTED, wrap=355,
    ).pack(anchor="w", padx=14, pady=(0, 10))
    button(explanation, "Recognise gestures", recognise, primary=True).pack(
        anchor="w", padx=14, pady=(0, 10)
    )


def result_table(parent, headings, rows):
    table = frame(parent, PANEL)
    table.pack(fill="x", padx=14, pady=(0, 10))
    for column in range(len(headings)):
        table.columnconfigure(column, weight=2 if column == 0 else 1)

    for row_number, values in enumerate([headings, *rows]):
        for column, value in enumerate(values):
            cell = label(table, str(value), 10, MUTED if row_number == 0 else INK,
                        bold=row_number == 0, padx=5, pady=1)
            cell.configure(bg=SOFT_BLUE if row_number % 2 == 0 else PANEL)
            cell.grid(row=row_number, column=column, sticky="ew")
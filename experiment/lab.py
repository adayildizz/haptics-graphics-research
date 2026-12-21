"""The lab launcher: one small window to start a real session.

    python -m experiment.lab        (or double-click "Deneyi Baslat.bat" on the lab PC)

The operator fills in the participant code, the condition (EA only, EA plus the cue, or hybrid), the exploring
hand and, for the cue, its shape (the design file's double pulse or the decaying click, config.CUE_SHAPES). Everything else comes from the design file (``configs/session.yaml``), exactly as
``python -m experiment.start`` uses it, so the two conditions differ only in ``cue_enabled``. The window checks
what it can before the start (calibration file, NI card, ESP32 on USB, earlier sessions of this participant)
and shows each as a green or red line. The full supervisor form (``experiment.gui --advanced``) is still one click
away under "Gelişmiş ayarlar", for rig checks and pilots, but a real session needs nothing from it. That window
opens on the design file; on Apply only the settings changed there are saved (start.ADVANCED_OVERRIDES) and the
window comes back here without starting anything. The launcher then uses them, shows them as a warning, and
"Gelişmiş değişiklikleri sil" goes back to the design file alone.

The checks and the session list are plain functions, so they are tested without a window (tests/test_lab.py).
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import constant_stimuli, data_logger
from .config import CUE_SHAPES, GUIDANCE_FIXED_PRESET, GUIDANCE_PRESET_NAMES, GUIDANCE_TUNABLE_PRESETS, ExperimentConfig, config_to_dict, load_experiment_config
from .force_session import cal_file_path
from .start import (
    ADVANCED_OVERRIDES,
    LEVEL_SETS,
    RESOLVED_CONFIG,
    SESSION_CONFIG,
    condition_of_snapshot,
    cue_shape_name,
    level_set_name,
    main_trial_count,
    read_overrides,
    session_config,
    write_overrides,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

CONDITION_LABELS = {
    "ea": "Sadece EA",
    "cue": "EA + titreşim (üst kenar darbesi)",
    "guide": "EA + yönlendirme (üst kenar darbesi yok)",
    "hybrid": "Hibrit (titreşim + rastgele yarısında yönlendirme)",
}
# The cue's two shapes (config.CUE_SHAPES; Ada, 20 Dec: both tried in the lab). The first is the default.
CUE_SHAPE_LABELS = {
    "pulses": "Çift darbe (200 Hz, 2 × 25 ms)",
    "click": "Sönümlü tık (150 Hz, 40 ms)",
}
CUE_SHAPE_SHORT = {"pulses": "çift darbe", "click": "sönümlü tık", "custom": "özel (gelişmiş ayarlar)"}
NOISE_LABELS = {"white": "beyaz", "brown": "kahverengi (brown)"}
WITH_CUE = ("cue", "hybrid")  # the conditions with the top-edge cue, where its shape matters
WITH_GUIDANCE = ("guide", "hybrid")  # the conditions with the guidance pull, where its waveform matters


# Ada, 21 Dec: we are piloting now, so the tunable waveform mode is open for any participant code. Set this back to
# False when the pilot ends: the mode is then open only to PILOT/TEST codes or a level set. Either way, choosing a
# tunable waveform makes the session a pilot (start.session_config: pilot_session, saved under data/pilot/).
PILOT_OPEN_FOR_ALL = True


def guide_bar_open(participant: str, condition: str, level_set: str | None) -> bool:
    """The waveform bar is for pilots only (Ada, 21 Dec): a guidance condition, and a PILOT/TEST code or a level set
    (or any code while PILOT_OPEN_FOR_ALL is on)."""
    pilot = PILOT_OPEN_FOR_ALL or data_logger.is_pilot_code(participant) or level_set is not None
    return condition in WITH_GUIDANCE and pilot
HAND_LABELS = {"right": "Sağ el", "left": "Sol el"}
PARTICIPANT_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")

OK, WARN, FAIL = "ok", "warn", "fail"
# The noise level bar (Ada, 20 Dec): for the pilot's listening test. A level other than the design file's is a
# warning, so real sessions keep one level for everyone; the level used is in the session's config snapshot.
NOISE_VOLUME_RANGE = (0.05, 1.0)
NOISE_VOLUME_STEP = 0.05
NOISE_PREVIEW_S = 3.0


@dataclass(frozen=True)
class Check:
    """One line of the readiness list: ``state`` is ok, warn (start allowed after a question) or fail (no start)."""

    name: str
    state: str
    detail: str


@dataclass(frozen=True)
class PastSession:
    session_id: str
    condition: str  # "ea" | "cue" | "hybrid"
    trials: int  # main-block trials answered (practice excluded)
    cue_shape: str = ""  # "pulses" | "click" | "custom" for sessions with the cue, "" without
    folder: Path | None = None  # where its files are (its session folder, or the data folder for older sessions)

    @property
    def cue_shape_suffix(self) -> str:
        return f", {CUE_SHAPE_SHORT[self.cue_shape]}" if self.cue_shape else ""


# --------------------------------------------------------------------------------------------------- checks


def participant_problem(participant: str) -> str | None:
    """Why this participant code cannot be used, or None. Codes go into file names, so only safe characters."""
    text = participant.strip()
    if not text:
        return "Katılımcı kodunu yaz (ör. P03)."
    if not PARTICIPANT_PATTERN.fullmatch(text):
        return "Kodda sadece harf, rakam, - ve _ olabilir (ör. P03)."
    return None


def past_sessions(participant: str, data_dir: Path = data_logger.DATA_DIR) -> list[PastSession]:
    """This participant's earlier sessions in the data folder, oldest first, with their condition."""
    participant = participant.strip()
    if not participant or not data_dir.is_dir():
        return []
    pattern = re.compile(rf"{re.escape(participant)}_(\d{{8}}_\d{{6}})_config\.json")
    found = []
    for path in data_logger.find_files(data_dir, f"{participant}_*_config.json"):
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        try:
            snapshot = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        session_id = f"{participant}_{match.group(1)}"
        condition = condition_of_snapshot(snapshot)
        shape = _snapshot_cue_shape(snapshot) if condition in WITH_CUE else ""
        trials_path = path.with_name(f"{session_id}_trials.csv")
        found.append(PastSession(session_id, condition, _main_trials(trials_path), shape, path.parent))
    found.sort(key=lambda session: session.session_id.removeprefix(participant))  # by date and time, oldest first
    return found


def _snapshot_cue_shape(snapshot: dict) -> str:
    """The cue shape a session's config snapshot used ("" if it has no pattern); before the click, pulses."""
    if "cue_frequency_hz" not in snapshot:
        return ""
    for name, values in CUE_SHAPES.items():
        if all(abs(float(snapshot.get(key, 0.0)) - value) < 1e-9 for key, value in values.items()):
            return name
    return "custom"


def _read_rows(path: Path) -> list[dict]:
    try:
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def _main_trials(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        with path.open(newline="") as handle:
            return sum(1 for row in csv.DictReader(handle) if str(row.get("is_practice", "0")) in ("0", ""))
    except OSError:
        return 0


def check_calibration(cfg: ExperimentConfig) -> Check:
    if not cfg.force_sensor:
        return Check("Kuvvet sensörü", WARN, "Kapalı: bu oturumda kuvvet kaydedilmez.")
    path = cal_file_path(cfg.force_cal_file)
    if path.is_file():
        return Check("Kalibrasyon dosyası", OK, cfg.force_cal_file)
    return Check("Kalibrasyon dosyası", FAIL, f"Bulunamadı: {path}")


def check_force_card(cfg: ExperimentConfig) -> Check:
    """Whether NI-DAQmx sees the card the design file names. Never raises."""
    if not cfg.force_sensor:
        return Check("NI kartı", OK, "Kuvvet sensörü kapalı, kart gerekmiyor.")
    try:
        import nidaqmx.system  # type: ignore[import-not-found]
    except Exception:
        return Check("NI kartı", WARN, "nidaqmx kurulu değil; kart kontrol edilemedi (lab PC'de olmalı).")
    try:
        names = [device.name for device in nidaqmx.system.System.local().devices]
    except Exception as exc:  # the driver is missing or broken
        return Check("NI kartı", WARN, f"Kart listesi okunamadı: {exc}")
    if cfg.force_device in names:
        return Check("NI kartı", OK, f"{cfg.force_device} bulundu.")
    shown = ", ".join(names) if names else "hiç kart yok"
    return Check("NI kartı", FAIL, f"{cfg.force_device} bulunamadı ({shown}). Kart takılı mı, NI MAX'te adı ne?")


def check_cue(cfg: ExperimentConfig, ports=None) -> Check:
    """Whether the ESP32 is on USB (cue, guidance or both). ``ports`` is pyserial's list, for tests."""
    if not cfg.uses_esp32:
        return Check("Titreşim (ESP32)", OK, "Bu koşulda kullanılmıyor.")
    if cfg.cue_connection != "usb":
        return Check("Titreşim (ESP32)", WARN, f"Bluetooth ({cfg.cue_device_name}): başlangıç ekranında bağlanır.")
    if cfg.cue_port != "auto":
        return Check("Titreşim (ESP32)", OK, f"Port {cfg.cue_port} (elle verilmiş).")
    from .cue_link import ESPRESSIF_USB_VID, USB_SERIAL_CHIPS, usb_candidates

    if ports is None:
        try:
            from serial.tools import list_ports  # type: ignore[import-not-found]
        except Exception:
            return Check("Titreşim (ESP32)", FAIL, "pyserial kurulu değil: python -m pip install pyserial")
        ports = list_ports.comports()
    # The launcher re-runs its checks on every click, so this only reads the port list; opening ports to ask the
    # firmware (cue_link.probe_port) happens once, when the session connects.
    candidates = usb_candidates(ports)
    if not candidates:
        return Check(
            "Titreşim (ESP32)", FAIL, "USB'de hiç seri cihaz yok. Kart takılı mı, kablo veri kablosu mu (şarj kablosu değil)?"
        )
    first = candidates[0]
    if first.vid == ESPRESSIF_USB_VID:
        return Check("Titreşim (ESP32)", OK, f"{first.device} üzerinde bulundu.")
    if first.vid in USB_SERIAL_CHIPS:
        return Check(
            "Titreşim (ESP32)", OK, f"{first.device} ({USB_SERIAL_CHIPS[first.vid]} çipli kart); başlarken doğrulanır."
        )
    names = ", ".join(port.device for port in candidates)
    return Check(
        "Titreşim (ESP32)", WARN, f"ESP32 kimliği görünmüyor; başlarken şu portlar denenecek: {names}."
    )


def check_history(participant: str, condition: str, sessions: list[PastSession]) -> Check:
    """Earlier sessions; the order is fixed (Ada, 14 Dec): EA only first, then EA plus the cue."""
    if not any(s.condition == "ea" for s in sessions) and condition != "ea":
        return Check(
            "Koşul sırası", WARN, f"{participant} için önce Sadece EA oturumu yapılır; bu kodla EA kaydı yok."
        )
    if not sessions:
        return Check("Önceki oturumlar", OK, "Bu katılımcının kaydı yok: ilk oturum.")
    done = ", ".join(f"{CONDITION_LABELS[s.condition]}{s.cue_shape_suffix} ({s.trials} deneme)" for s in sessions)
    if any(s.condition == condition for s in sessions):
        return Check(
            "Önceki oturumlar",
            WARN,
            f"{participant} bu koşulu zaten yapmış: {done}. Kod ve koşul doğru mu?",
        )
    return Check("Önceki oturumlar", OK, f"Daha önce: {done}.")


def check_noise(cfg: ExperimentConfig, design_volume: float) -> Check:
    """Warn when the bar moved the noise level away from the design file's: fine for a pilot, not for real data."""
    if not cfg.masking_noise:
        return Check("Gürültü seviyesi", OK, "Gürültü kapalı (tasarım dosyası).")
    if abs(cfg.masking_noise_volume - design_volume) < 1e-9:
        return Check("Gürültü seviyesi", OK, f"{cfg.masking_noise_volume:.2f} (tasarım dosyasındaki).")
    return Check(
        "Gürültü seviyesi",
        WARN,
        f"PİLOT: {cfg.masking_noise_volume:.2f}, tasarım dosyasında {design_volume:.2f}. "
        "Gerçek oturumlarda herkes aynı seviyeyi duymalı.",
    )


def check_advanced(overrides: dict, path: Path = SESSION_CONFIG) -> Check:
    """Warn when the advanced window changed settings away from the design file: fine for a pilot, not for data."""
    if not overrides:
        return Check("Gelişmiş ayarlar", OK, "Değişiklik yok, tasarım dosyası olduğu gibi.")
    design = config_to_dict(load_experiment_config(path))
    changes = ", ".join(f"{key} {design.get(key)} → {value}" for key, value in overrides.items())
    return Check(
        "Gelişmiş ayarlar", WARN, f"PİLOT: tasarım dosyasından farklı: {changes}. Oturum data/pilot/ altına kaydedilir."
    )


def design_noise_volume(path: Path = SESSION_CONFIG) -> float:
    return load_experiment_config(path).masking_noise_volume


def start_noise_preview(volume: float, kind: str) -> bool:  # pragma: no cover - needs a sound card
    """Play the session's masking noise at ``volume`` (for "Dinle"); moving the bar while it plays changes it."""
    from . import masking_noise

    return masking_noise.start(volume, kind)


def stop_noise_preview() -> None:  # pragma: no cover - needs a sound card
    """Stop the preview and let go of the sound card, so the session can open it."""
    import pygame

    from . import masking_noise

    masking_noise.stop()
    if pygame.mixer.get_init() is not None:
        pygame.mixer.quit()


def readiness(cfg: ExperimentConfig, condition: str, data_dir: Path = data_logger.DATA_DIR) -> list[Check]:
    sessions = past_sessions(cfg.participant_id, data_dir)
    return [
        check_history(cfg.participant_id, condition, sessions),
        check_calibration(cfg),
        check_force_card(cfg),
        check_cue(cfg),
    ]


def design_summary(cfg: ExperimentConfig) -> str:
    """The fixed design in two short lines, so the operator sees what will run without being able to change it."""
    levels = ", ".join(f"{level * 100:+g}%" for level in constant_stimuli.compute_levels(cfg))
    n_main, n_catch = main_trial_count(cfg)
    noise = (
        f"{NOISE_LABELS.get(cfg.masking_noise_type, cfg.masking_noise_type)} {cfg.masking_noise_volume:.2f}"
        if cfg.masking_noise
        else "kapalı"
    )
    text = (
        f"Referans {cfg.base_height_mm:g} mm, çubuk {cfg.bar_width_mm:g} mm,\n"
        f"seviyeler {levels} (set: {level_set_name(cfg)})\n"
        f"Alıştırma {cfg.n_practice_trials} deneme, ana blok {n_main} deneme ({n_catch} kontrol), "
        f"süre sınırı {cfg.response_timeout_s:g} sn, gürültü {noise}"
    )
    if cfg.cue_enabled:
        text += f"\nTitreşim: {CUE_SHAPE_SHORT[cue_shape_name(cfg)]}, {cue_pattern_text(cfg)}"
    if cfg.guidance_enabled:
        half = "rastgele yarısında" if cfg.guidance_hybrid else "her denemede"
        text += (
            f"\nYönlendirme {half}: eşik {cfg.guidance_threshold_mm:g} mm, "
            f"ortada ±{cfg.guidance_dead_zone_mm:g} mm boş, {cfg.guidance_min_interval_ms / 1000:g} sn ara"
        )
    return text


def cue_pattern_text(cfg: ExperimentConfig) -> str:
    """The PATTERN line the session sends to the ESP32, so the operator can match it with the serial monitor."""
    from .cue_link import CuePattern

    return CuePattern.from_config(cfg).line


def session_result(participant: str, data_dir: Path = data_logger.DATA_DIR) -> str:
    """One line about the newest session of this participant, for the window after the session ends."""
    sessions = past_sessions(participant, data_dir)
    if not sessions:
        return "Oturum kaydı bulunamadı (oturum başlamadan kapanmış olabilir)."
    last = sessions[-1]
    rows = _read_rows((last.folder or data_dir) / f"{last.session_id}_trials.csv") if last.trials else []
    main_rows = [row for row in rows if str(row.get("is_practice", "0")) in ("0", "")]
    if not main_rows:
        return f"{last.session_id}: ana bloktan cevap kaydedilmedi."
    correct = sum(str(row.get("correct")) == "1" for row in main_rows)
    return (
        f"{last.session_id} ({CONDITION_LABELS[last.condition]}{last.cue_shape_suffix}): {len(main_rows)} deneme, "
        f"%{100 * correct / len(main_rows):.0f} doğru."
    )


def write_resolved(cfg: ExperimentConfig, path: Path = RESOLVED_CONFIG) -> Path:
    path.write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
    return path


def session_command(cfg: ExperimentConfig, config_path: Path, windowed: bool) -> list[str]:
    cmd = [sys.executable, "-m", "experiment.main", "--config", str(config_path), "--participant", cfg.participant_id]
    if windowed:
        cmd.append("--windowed")
    return cmd


# --------------------------------------------------------------------------------------------------- window

COLORS = {OK: "#1b7f3b", WARN: "#b26a00", FAIL: "#b3261e"}
SYMBOLS = {OK: "✓", WARN: "!", FAIL: "✗"}


def parse_args(argv: list[str] | None = None):
    import argparse

    parser = argparse.ArgumentParser(prog="python -m experiment.lab", description="The lab launcher window.")
    parser.add_argument(
        "--levels", choices=sorted(LEVEL_SETS), help="Pilot level set (default: the design file's levels)."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - the window itself is checked by hand
    import tkinter as tk
    from tkinter import messagebox, ttk

    level_set = parse_args(argv).levels
    root = tk.Tk()
    root.title("Deney Başlatıcı" + (f" — seviye seti: {level_set}" if level_set else ""))
    # Fit the screen (a laptop's may be shorter than the form): START and the bottom row stay pinned at the bottom,
    # and the form above them scrolls when it does not fit (Ada, 21 Dec: START was cut off in the hybrid condition).
    height = min(990, root.winfo_screenheight() - 80)
    root.geometry(f"660x{height}")
    root.minsize(580, min(520, height))

    base = ("TkDefaultFont", 13)
    big = ("TkDefaultFont", 20, "bold")
    style = ttk.Style()
    style.configure("Big.TRadiobutton", font=("TkDefaultFont", 14))
    style.configure("Small.TLabel", foreground="#555555", font=("TkDefaultFont", 10))

    participant_var = tk.StringVar()
    condition_var = tk.StringVar(value="")
    hand_var = tk.StringVar(value="")
    shape_var = tk.StringVar(value=next(iter(CUE_SHAPE_LABELS)))  # the design file's pattern by default
    design_volume = design_noise_volume()
    noise_var = tk.DoubleVar(value=design_volume)
    windowed_var = tk.BooleanVar(value=False)
    state: dict = {"process": None, "cfg": None}

    footer = ttk.Frame(root, padding=(24, 8, 24, 16))
    footer.pack(side="bottom", fill="x")
    ttk.Separator(root).pack(side="bottom", fill="x")
    canvas = tk.Canvas(root, highlightthickness=0)
    scrollbar = ttk.Scrollbar(root, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    frame = ttk.Frame(canvas, padding=(24, 24, 24, 8))
    frame_window = canvas.create_window((0, 0), window=frame, anchor="nw")
    frame.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(frame_window, width=e.width))

    def on_wheel(event) -> None:
        if frame.winfo_height() > canvas.winfo_height():
            delta = event.delta if abs(event.delta) < 120 else event.delta // 120  # macOS small, Windows 120 steps
            canvas.yview_scroll(-delta, "units")

    root.bind_all("<MouseWheel>", on_wheel)

    tk.Label(frame, text="Çubuk Yüksekliği Deneyi", font=big).pack(anchor="w")
    ttk.Label(frame, text="Adımları doldur, kontroller yeşilse Başlat'a bas.", style="Small.TLabel").pack(
        anchor="w", pady=(0, 4 if level_set else 16)
    )
    if level_set:
        tk.Label(
            frame, text=f"PİLOT: seviye seti '{level_set}' (normal değil)", font=base, fg="#b26a00"
        ).pack(anchor="w", pady=(0, 12))

    tk.Label(frame, text="1. Katılımcı kodu", font=base).pack(anchor="w")
    entry = tk.Entry(frame, textvariable=participant_var, font=("TkDefaultFont", 18), width=12)
    entry.pack(anchor="w", pady=(4, 12))
    entry.focus_set()

    tk.Label(frame, text="2. Koşul", font=base).pack(anchor="w")
    for key, label in CONDITION_LABELS.items():
        ttk.Radiobutton(frame, text=label, value=key, variable=condition_var, style="Big.TRadiobutton").pack(
            anchor="w", padx=12
        )

    tk.Label(frame, text="3. Katılımcının keşif eli", font=base).pack(anchor="w", pady=(12, 0))
    hand_row = ttk.Frame(frame)
    hand_row.pack(anchor="w", padx=12)
    for key, label in HAND_LABELS.items():
        ttk.Radiobutton(hand_row, text=label, value=key, variable=hand_var, style="Big.TRadiobutton").pack(
            side="left", padx=(0, 24)
        )

    tk.Label(frame, text="4. Titreşim deseni (üst kenar darbeli koşullarda)", font=base).pack(anchor="w", pady=(12, 0))
    shape_row = ttk.Frame(frame)
    shape_row.pack(anchor="w", padx=12)
    shape_buttons = []
    for key, label in CUE_SHAPE_LABELS.items():
        button = ttk.Radiobutton(shape_row, text=label, value=key, variable=shape_var, style="Big.TRadiobutton")
        button.pack(anchor="w")
        shape_buttons.append(button)

    tk.Label(frame, text="5. Gürültü seviyesi (kulaklık)", font=base).pack(anchor="w", pady=(12, 0))
    noise_row = ttk.Frame(frame)
    noise_row.pack(anchor="w", padx=12, fill="x")
    low, high = NOISE_VOLUME_RANGE
    noise_scale = tk.Scale(
        noise_row,
        variable=noise_var,
        from_=low,
        to=high,
        resolution=NOISE_VOLUME_STEP,
        orient="horizontal",
        length=300,
        showvalue=True,
        font=("TkDefaultFont", 11),
    )
    noise_scale.pack(side="left")
    listen_button = ttk.Button(noise_row, text=f"Dinle ({NOISE_PREVIEW_S:g} sn)")
    listen_button.pack(side="left", padx=(16, 8), pady=(14, 0))
    ttk.Button(noise_row, text="Varsayılan", command=lambda: noise_var.set(design_volume)).pack(
        side="left", pady=(14, 0)
    )

    design_preset = load_experiment_config(SESSION_CONFIG).guidance_preset
    preset_var = tk.IntVar(value=1)  # the tunable mode's first choice: 50 Hz at twice the level
    tuned_var = tk.BooleanVar(value=False)  # False: "ayarlamasız", the lab guidance sketch as it is
    tk.Label(frame, text="6. Yönlendirme dalgası", font=base).pack(anchor="w", pady=(12, 0))
    mode_row = ttk.Frame(frame)
    mode_row.pack(anchor="w", padx=12)
    mode_buttons = []
    for value, label in (
        (False, f"Ayarlamasız ({GUIDANCE_PRESET_NAMES[GUIDANCE_FIXED_PRESET]})"),
        (True, "Ayarlamalı (sadece pilot): 0-8 çekiş dizileri"),
    ):
        button = ttk.Radiobutton(mode_row, text=label, value=value, variable=tuned_var, style="Big.TRadiobutton")
        button.pack(anchor="w")
        mode_buttons.append(button)
    preset_row = ttk.Frame(frame)
    preset_row.pack(anchor="w", padx=12, fill="x")
    preset_scale = tk.Scale(
        preset_row,
        variable=preset_var,
        from_=0,
        to=GUIDANCE_TUNABLE_PRESETS - 1,
        resolution=1,
        orient="horizontal",
        length=300,
        showvalue=True,
        font=("TkDefaultFont", 11),
    )
    preset_scale.pack(side="left")
    preset_name = tk.Label(preset_row, font=("TkDefaultFont", 11), fg="#555555")
    preset_name.pack(side="left", padx=(16, 0), pady=(14, 0))
    preset_hint = ttk.Label(frame, style="Small.TLabel", justify="left", wraplength=560)
    preset_hint.pack(anchor="w", padx=12)

    checks_box = ttk.LabelFrame(frame, text="Hazırlık kontrolü", padding=10)
    checks_box.pack(fill="x", pady=(16, 8))
    checks_frame = ttk.Frame(checks_box)
    checks_frame.pack(fill="x")

    summary_var = tk.StringVar()
    ttk.Label(frame, textvariable=summary_var, style="Small.TLabel", justify="left").pack(anchor="w", pady=(0, 8))

    start_button = tk.Button(
        footer, text="BAŞLAT", font=big, bg="#1b7f3b", fg="white", activebackground="#14662f", height=1
    )
    start_button.pack(fill="x", pady=(0, 8))

    result_var = tk.StringVar()
    tk.Label(footer, textvariable=result_var, font=base, wraplength=560, justify="left").pack(anchor="w")

    bottom = ttk.Frame(footer)
    bottom.pack(side="bottom", fill="x")
    ttk.Checkbutton(bottom, text="Pencereli (sadece deneme için)", variable=windowed_var).pack(side="left")

    def open_advanced() -> None:
        # The window opens on the design file (plus the changes applied before) and, on Apply or close, comes back
        # here; it never starts a session itself.
        if state.get("advanced") is not None or state["process"] is not None:
            return
        try:
            state["advanced"] = subprocess.Popen([sys.executable, "-m", "experiment.gui", "--advanced"], cwd=REPO_ROOT)
        except OSError as exc:
            messagebox.showerror("Açılamadı", str(exc))
            return
        root.withdraw()
        threading.Thread(target=wait_advanced, daemon=True).start()

    def wait_advanced() -> None:
        state["advanced"].wait()
        root.after(0, advanced_closed)

    def advanced_closed() -> None:
        state["advanced"] = None
        root.deiconify()
        root.lift()
        refresh()

    def clear_advanced() -> None:
        write_overrides({})
        refresh()

    ttk.Button(bottom, text="Gelişmiş ayarlar…", command=open_advanced).pack(side="right")
    clear_button = ttk.Button(bottom, text="Gelişmiş değişiklikleri sil", command=clear_advanced)
    clear_button.pack(side="right", padx=(0, 8))

    def current() -> tuple[ExperimentConfig | None, list[Check], str | None]:
        problem = participant_problem(participant_var.get())
        if problem:
            return None, [], problem
        if not condition_var.get():
            return None, [], "Koşulu seç."
        if not hand_var.get():
            return None, [], "Keşif elini seç."
        with_cue = condition_var.get() in WITH_CUE
        overrides = read_overrides()
        cfg = session_config(
            SESSION_CONFIG,
            participant_var.get().strip(),
            condition_var.get(),
            hand_var.get(),
            level_set,
            shape_var.get() if with_cue else None,
            noise_var.get(),
            overrides,
            preset_var.get()
            if tuned_var.get() and guide_bar_open(participant_var.get(), condition_var.get(), level_set)
            else None,
        )
        checks = [*readiness(cfg, condition_var.get()), check_noise(cfg, design_volume), check_advanced(overrides)]
        return cfg, checks, None

    def refresh(*_args) -> None:
        clear_button.configure(state="normal" if ADVANCED_OVERRIDES.exists() else "disabled")
        for button in shape_buttons:
            button.configure(state="normal" if condition_var.get() in WITH_CUE else "disabled")
        pilot_open = guide_bar_open(participant_var.get(), condition_var.get(), level_set)
        if not pilot_open:
            tuned_var.set(False)  # a real session always plays the lab sketch as it is
        mode_buttons[0].configure(state="normal" if condition_var.get() in WITH_GUIDANCE else "disabled")
        mode_buttons[1].configure(state="normal" if pilot_open else "disabled")
        open_bar = pilot_open and tuned_var.get()
        preset_scale.configure(state="normal" if open_bar else "disabled", fg="black" if open_bar else "#999999")
        preset_name.configure(text=GUIDANCE_PRESET_NAMES[preset_var.get()] if open_bar else "")
        if condition_var.get() not in WITH_GUIDANCE:
            preset_hint.configure(text="Yönlendirmeli koşullarda (EA + yönlendirme, Hibrit).")
        elif not pilot_open:
            preset_hint.configure(text="Gerçek oturum: ayarlamasız. Ayarlamalı mod için kod PILOT… ya da TEST… ile başlasın (ya da lab.py: PILOT_OPEN_FOR_ALL = True).")
        elif not open_bar:
            preset_hint.configure(text="Arkadaşının kodu olduğu gibi (240 ms kesintisiz çekiş).")
        else:
            preset_hint.configure(text="Deney sırasında klavyenin üst sırasındaki 0-8 tuşlarıyla da değişir; her denemenin dalgası CSV'ye yazılır.")
        for child in checks_frame.winfo_children():
            child.destroy()
        try:
            cfg, checks, missing = current()
        except Exception as exc:
            cfg, checks, missing = None, [Check("Tasarım dosyası", FAIL, str(exc))], None
        if missing:
            tk.Label(checks_frame, text=missing, font=base, fg="#555555").pack(anchor="w")
        for check in checks:
            tk.Label(
                checks_frame,
                text=f"{SYMBOLS[check.state]}  {check.name}: {check.detail}",
                font=("TkDefaultFont", 11),
                fg=COLORS[check.state],
                wraplength=540,
                justify="left",
            ).pack(anchor="w")
        if cfg is not None:
            summary_var.set(design_summary(cfg))
        ready = cfg is not None and not any(c.state == FAIL for c in checks)
        start_button.configure(state="normal" if ready else "disabled", bg="#1b7f3b" if ready else "#b8b8b8")
        state["cfg"], state["checks"] = cfg, checks

    def listen() -> None:
        if state.get("preview"):
            return
        noise_cfg = load_experiment_config(SESSION_CONFIG)
        if not start_noise_preview(noise_var.get(), noise_cfg.masking_noise_type):
            messagebox.showerror("Ses yok", "Gürültü çalınamadı: ses kartı açılamadı. Konsola bak.")
            return
        state["preview"] = True
        listen_button.configure(state="disabled")

        def end() -> None:
            stop_noise_preview()
            state["preview"] = False
            listen_button.configure(state="normal")

        root.after(int(NOISE_PREVIEW_S * 1000), end)

    def on_noise_change(*_args) -> None:
        if state.get("preview"):
            start_noise_preview(noise_var.get(), load_experiment_config(SESSION_CONFIG).masking_noise_type)
        refresh()

    listen_button.configure(command=listen)

    def on_start() -> None:
        if state.get("preview"):
            return  # the preview holds the sound card for a moment more
        refresh()
        cfg = state.get("cfg")
        if cfg is None or state["process"] is not None:
            return
        warnings = [c for c in state["checks"] if c.state == WARN]
        if warnings:
            text = "\n\n".join(f"{c.name}: {c.detail}" for c in warnings)
            if not messagebox.askyesno("Emin misin?", f"{text}\n\nYine de başlatılsın mı?"):
                return
        cmd = session_command(cfg, write_resolved(cfg), windowed_var.get())
        try:
            state["process"] = subprocess.Popen(cmd, cwd=REPO_ROOT)
        except OSError as exc:
            messagebox.showerror("Başlatılamadı", str(exc))
            state["process"] = None
            return
        start_button.configure(bg="#b8b8b8")
        shape = f", {CUE_SHAPE_SHORT[cue_shape_name(cfg)]}" if cfg.cue_enabled else ""
        result_var.set(f"Oturum çalışıyor: {cfg.participant_id}, {CONDITION_LABELS[condition_var.get()]}{shape}…")
        start_button.configure(state="disabled")
        root.withdraw()
        threading.Thread(target=wait, args=(cfg.participant_id,), daemon=True).start()

    def wait(participant: str) -> None:
        code = state["process"].wait()
        root.after(0, done, participant, code)

    def done(participant: str, code: int) -> None:
        state["process"] = None
        root.deiconify()
        root.lift()
        line = session_result(participant)
        result_var.set(line if code == 0 else f"Oturum hata ile bitti (kod {code}). Konsola bak.\n{line}")
        refresh()

    start_button.configure(command=on_start)
    noise_var.trace_add("write", on_noise_change)
    for var in (participant_var, condition_var, hand_var, shape_var, preset_var, tuned_var):
        var.trace_add("write", refresh)
    refresh()
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

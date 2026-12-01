"""Pipeline complet pour une vidéo envoyée depuis l'interface web :
extraction des landmarks -> détection des coups -> vidéo annotée + résumé.

Réutilise les modules existants (landmark_extraction, strike_detection,
debug_viewer) sans les modifier : seul le rendu passe d'une fenêtre OpenCV
interactive à un fichier mp4 lisible dans un navigateur."""

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import pandas as pd

from punch_analyzer.debug_viewer import (
    STRIKE_FLASH_WINDOW_FRAMES,
    build_angle_lookup,
    build_extension_lookup,
    build_frame_landmarks,
    build_speed_lookup,
    draw_overlay,
    draw_strike_borders,
    format_overlay_lines,
    nearby_strikes,
)
from punch_analyzer.landmark_extraction import draw_skeleton, load_landmarker, process_video
from punch_analyzer.paths import csv_path_for_video
from punch_analyzer.strike_detection import (
    LEFT_WRIST_ID,
    RIGHT_WRIST_ID,
    Strike,
    compute_arm_geometry,
    compute_torso_center_velocity,
    compute_wrist_speed,
    detect_strikes,
    pivot_landmarks,
)

HAND_LABELS = {"left": "gauche", "right": "droite"}


@dataclass
class AnalysisResult:
    annotated_video: Path
    strikes: list[Strike]
    extension: pd.DataFrame  # frame_idx, timestamp_ms, left, right
    duration_s: float


def _encode_for_browser(raw_path: Path, output_path: Path) -> Path:
    """OpenCV écrit du mp4v, que les navigateurs ne lisent pas : on réencode en H.264."""
    if shutil.which("ffmpeg") is None:
        return raw_path
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_path),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path),
        ],
        check=True,
    )
    return output_path


def _render_annotated_video(
    video_path: Path,
    df: pd.DataFrame,
    strikes: list[Strike],
    lookups: dict[str, dict[int, float]],
    seek_ms: int,
    end_ms: int | None,
    work_dir: Path,
) -> Path:
    frame_landmarks = build_frame_landmarks(df)
    video = cv2.VideoCapture(str(video_path))
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if seek_ms:
        video.set(cv2.CAP_PROP_POS_MSEC, seek_ms)

    raw_path = work_dir / "annotated_raw.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_idx = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if end_ms is not None and seek_ms + frame_idx * 1000 / fps > end_ms:
            break
        if frame_idx in frame_landmarks:
            draw_skeleton(frame, frame_landmarks[frame_idx], width, height)
        active = nearby_strikes(frame_idx, strikes, STRIKE_FLASH_WINDOW_FRAMES)
        lines = format_overlay_lines(
            frame_idx,
            lookups["left_speed"].get(frame_idx),
            lookups["right_speed"].get(frame_idx),
            lookups["left_extension"].get(frame_idx),
            lookups["right_extension"].get(frame_idx),
            lookups["left_angle"].get(frame_idx),
            lookups["right_angle"].get(frame_idx),
            active,
        )
        draw_overlay(frame, lines[:3])
        draw_strike_borders(frame, active, width, height)
        writer.write(frame)
        frame_idx += 1

    video.release()
    writer.release()
    return _encode_for_browser(raw_path, work_dir / "annotated.mp4")


def analyze_video(
    video_path: Path,
    start_ms: int | None = None,
    end_ms: int | None = None,
    work_dir: Path | None = None,
) -> AnalysisResult:
    work_dir = work_dir or Path(tempfile.mkdtemp(prefix="cvboxing-"))
    process_video(load_landmarker(), video_path, work_dir, start_ms, end_ms)
    csv_path = csv_path_for_video(video_path, work_dir)
    if not csv_path.exists():
        raise ValueError("Aucune personne détectée dans la vidéo.")

    df = pd.read_csv(csv_path)
    strikes = detect_strikes(df)

    wide = pivot_landmarks(df)
    torso_velocity = compute_torso_center_velocity(wide)
    left_geometry = compute_arm_geometry(wide, "left")
    right_geometry = compute_arm_geometry(wide, "right")
    lookups = {
        "left_speed": build_speed_lookup(compute_wrist_speed(df, LEFT_WRIST_ID, torso_velocity)),
        "right_speed": build_speed_lookup(compute_wrist_speed(df, RIGHT_WRIST_ID, torso_velocity)),
        "left_extension": build_extension_lookup(left_geometry),
        "right_extension": build_extension_lookup(right_geometry),
        "left_angle": build_angle_lookup(left_geometry),
        "right_angle": build_angle_lookup(right_geometry),
    }

    timestamps = df.groupby("frame_idx")["timestamp_ms"].first()
    extension = pd.DataFrame(
        {
            "timestamp_ms": timestamps,
            "left": pd.Series(lookups["left_extension"]),
            "right": pd.Series(lookups["right_extension"]),
        }
    )

    seek_ms = max(0, start_ms or 0)
    annotated = _render_annotated_video(
        video_path, df, strikes, lookups, seek_ms, end_ms, work_dir
    )
    duration_s = float(timestamps.max()) / 1000 if len(timestamps) else 0.0
    return AnalysisResult(annotated, strikes, extension, duration_s)


def strikes_table(strikes: list[Strike], offset_ms: int = 0) -> pd.DataFrame:
    rows = [
        {
            "temps (s)": round((s.timestamp_ms + offset_ms) / 1000, 2),
            "main": HAND_LABELS[s.hand],
            "vitesse": round(s.speed, 2),
            "extension": round(s.extension_ratio, 2) if s.extension_ratio is not None else None,
            "confirmé": "oui" if s.geometric_pass else "non",
        }
        for s in strikes
    ]
    return pd.DataFrame(rows, columns=["temps (s)", "main", "vitesse", "extension", "confirmé"])

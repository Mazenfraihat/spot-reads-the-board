"""From prototypes/Jairon, run: python3 live_camera.py."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from jairon import find_board, flatten, normalize_lighting, binarize, find_writing
from board_ocr import transcribe_extraction


WINDOW = "Live whiteboard detection"
SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "data" / "camera_samples"
EXTRACTION_DIR = Path(__file__).resolve().parents[2] / "results" / "extracted wrting"


def annotate(frame, max_size):
    """Detect on a smaller image and draw corners on the original preview."""
    height, width = frame.shape[:2]
    scale = min(1.0, max_size / max(height, width))
    small = cv2.resize(frame, (max(1, round(width * scale)),
                               max(1, round(height * scale)))) if scale < 1 else frame
    started = time.perf_counter()
    corners, _, confident = find_board(small)
    elapsed = time.perf_counter() - started
    if corners is not None and confident:
        label, color = "WHITEBOARD DETECTED", (0, 220, 0)
    else:
        label, color = "NO WHITEBOARD DETECTED", (0, 0, 255)

    preview = frame.copy()
    if corners is not None and confident:
        ratio = np.array([width / small.shape[1], height / small.shape[0]])
        points = np.rint(corners * ratio).astype(np.int32)
        cv2.polylines(preview, [points], True, color, 3)
    cv2.rectangle(preview, (0, 0), (width, 78), (25, 25, 25), -1)
    font_scale = min(0.7, max(0.3, width / 850))
    cv2.putText(preview, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, 2, cv2.LINE_AA)
    action = "E: extract writing" if confident and corners is not None else "Point at a board"
    cv2.putText(preview, f"{action} | S: save | Q: quit | {elapsed * 1000:.0f} ms",
                (12, 60), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.75,
                (240, 240, 240), 1, cv2.LINE_AA)
    return preview, label


def save_frame(frame, directory=SNAPSHOT_DIR):
    """Save the raw camera input, without detection overlays, for regression testing."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"camera_{time.time_ns()}.png"
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Could not save camera frame to {path}")
    return path


def next_board_directory(directory):
    """Reserve the next numbered folder, preserving all previous extractions."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.name[6:]) for path in directory.iterdir()
               if path.name.startswith("board ") and path.name[6:].isdigit()]
    number = max(numbers, default=0) + 1
    while True:
        destination = directory / f"board {number}"
        try:
            destination.mkdir()
            return destination
        except FileExistsError:
            number += 1


def extract_writing(frame, max_size=640, directory=EXTRACTION_DIR):
    """Save a full-resolution board and writing images; this is not OCR."""
    height, width = frame.shape[:2]
    scale = min(1.0, max_size / max(height, width))
    small = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale)))) if scale < 1 else frame
    corners, _, confident = find_board(small)
    if corners is None or not confident:
        return None
    ratio = np.array([width / small.shape[1], height / small.shape[0]], np.float32)
    original_corners = (corners * ratio).astype(np.float32)
    detected = frame.copy()
    cv2.polylines(detected, [original_corners.astype(np.int32)], True, (0, 220, 0), 3)
    board = flatten(frame, original_corners)
    normalized = normalize_lighting(board)
    writing = 255 - binarize(normalized)  # dark ink on a white background
    regions, _ = find_writing(normalized, board)
    destination = next_board_directory(directory)
    for name, image in (("step_1_detected_whiteboard.png", detected),
                        ("step_2_flattened_board.png", board),
                        ("step_3_normalized_lighting.png", normalized),
                        ("step_4_extracted_writing.png", writing),
                        ("step_5_writing_regions.png", regions)):
        if not cv2.imwrite(str(destination / name), image):
            raise OSError(f"Could not save {destination / name}")
    return destination


def run_camera(camera=0, max_size=640, frame_timeout=5.0):
    capture = cv2.VideoCapture(camera)
    try:
        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot open camera {camera}. Try --camera 1, close other camera apps, "
                "and allow camera access for your terminal or IDE in macOS "
                "System Settings > Privacy & Security > Camera."
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        print(f"Camera {camera} opened. E: extract writing; S: save frame; Q / Esc: quit.", flush=True)
        waiting = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(waiting, "Waiting for camera frames...", (35, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
        cv2.putText(waiting, "Q / Esc: quit", (35, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
        cv2.imshow(WINDOW, waiting)
        missing_since = None
        window_seen = False
        last_label = None
        notice = ""
        notice_until = 0.0
        notice_color = (0, 220, 0)
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                now = time.monotonic()
                if missing_since is None:
                    missing_since = now
                    print(f"Waiting for camera {camera}; retrying for up to {frame_timeout:g} seconds...", flush=True)
                if now - missing_since >= frame_timeout:
                    raise RuntimeError(
                        f"Camera {camera} delivered no frames for {frame_timeout:g} seconds. "
                        "Close other camera apps and check the connection. Try another "
                        "camera with --camera 1, or allow more startup time with --frame-timeout 15."
                    )
                # Clear any stale detection while the feed is unavailable.
                preview = waiting
                delay = 50
            else:
                if missing_since is not None:
                    print("Camera frames recovered.", flush=True)
                    missing_since = None
                    last_label = None
                preview, label = annotate(frame, max_size)
                if label != last_label:
                    print(label, flush=True)
                    last_label = label
                delay = 1
            if notice and time.monotonic() < notice_until:
                preview = preview.copy()
                height, width = preview.shape[:2]
                cv2.rectangle(preview, (0, height - 52), (width, height), (25, 25, 25), -1)
                text_width = cv2.getTextSize(notice, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
                font_scale = 0.7 * min(1.0, (width - 24) / max(text_width, 1))
                cv2.putText(preview, notice, (12, height - 18), cv2.FONT_HERSHEY_SIMPLEX,
                            font_scale, notice_color, 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, preview)
            # Pump GUI events even during startup or a temporary frame outage.
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("e"), ord("E")) and ok and frame is not None and frame.size:
                if label != "WHITEBOARD DETECTED":
                    print("No accepted whiteboard. Point at the board before pressing E.", flush=True)
                    notice = "No whiteboard detected - nothing extracted"
                    notice_color = (0, 200, 255)
                else:
                    destination = None
                    try:
                        destination = extract_writing(frame, max_size)
                        print(f"Writing images saved to: {destination}" if destination else
                              "No accepted whiteboard in this frame; nothing saved.", flush=True)
                        if destination is not None:
                            transcribe_extraction(destination)
                            notice = "Writing has been extracted"
                            notice_color = (0, 220, 0)
                        else:
                            notice = "No whiteboard detected - nothing extracted"
                            notice_color = (0, 200, 255)
                    except (OSError, cv2.error, RuntimeError) as error:
                        print(f"Could not extract writing: {error}", file=sys.stderr)
                        notice = ("Writing extracted; text recognition failed" if destination is not None
                                  else "Extraction failed - see terminal")
                        notice_color = (0, 200, 255)
                notice_until = time.monotonic() + 4.0
            if key in (ord("s"), ord("S")) and ok and frame is not None and frame.size:
                try:
                    print(f"Saved raw camera frame: {save_frame(frame)}", flush=True)
                except (OSError, cv2.error) as error:
                    print(f"Could not save frame: {error}", file=sys.stderr)
            try:
                visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = -1  # Visibility queries are not supported by every backend.
            if visible >= 1:
                window_seen = True
            elif visible == 0 and window_seen:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def positive_seconds(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return number


def main():
    parser = argparse.ArgumentParser(description="Detect whiteboards using a live camera.")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--max-size", type=positive_int, default=640,
                        help="maximum detection image dimension; lower is faster (default: 640)")
    parser.add_argument("--frame-timeout", type=positive_seconds, default=5.0,
                        help="seconds to retry missing frames before stopping (default: 5)")
    args = parser.parse_args()
    try:
        run_camera(args.camera, args.max_size, args.frame_timeout)
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

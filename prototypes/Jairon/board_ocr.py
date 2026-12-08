"""Local Apple Vision OCR for the Mac camera prototype."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def recognize_text(image_path):
    if sys.platform != "darwin":
        raise RuntimeError("This OCR backend requires macOS; the extracted images are still available.")
    source = Path(__file__).with_name("recognize_text.swift")
    cache = source.parent / "__pycache__" / "vision_ocr"
    executable = cache / "recognize_text"
    try:
        if not executable.exists() or executable.stat().st_mtime < source.stat().st_mtime:
            compiler = shutil.which("swiftc")
            if not compiler:
                raise RuntimeError("OCR needs Apple's command-line tools. Install them with xcode-select --install.")
            cache.mkdir(parents=True, exist_ok=True)
            build = subprocess.run([compiler, str(source), "-module-cache-path", str(cache / "modules"),
                                    "-o", str(executable)], capture_output=True, text=True, timeout=120)
            if build.returncode:
                raise RuntimeError(f"Could not build OCR helper: {build.stderr.strip()}")
        result = subprocess.run([str(executable), str(Path(image_path).resolve())],
                                capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "OCR helper failed")
        text = json.loads(result.stdout)["text"]
        if not isinstance(text, str):
            raise ValueError("OCR response did not contain text")
        return text.strip()
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("OCR timed out; the extracted board images were saved.") from error
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"Could not read OCR output: {error}") from error


def transcribe_extraction(directory):
    """Save the recognized text and print it once for this extraction."""
    directory = Path(directory)
    print("Recognizing board text...", flush=True)
    text = recognize_text(directory / "step_3_normalized_lighting.png")
    path = directory / "recognized_text.txt"
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")
    print(f"\nRecognized text:\n{text}\n" if text else "No readable text was recognized in this frame.", flush=True)
    print(f"Text saved to: {path}", flush=True)
    return text

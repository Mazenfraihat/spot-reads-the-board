# Live whiteboard detection

From the repository root, using the Python environment that runs `jairon.py`:

```bash
cd prototypes/Jairon
source ../../.venv/bin/activate
python3 live_camera.py
```

The preview outlines a detected board and shows:

- Green: **WHITEBOARD DETECTED** — the detector accepted the candidate.
- Red: **NO WHITEBOARD DETECTED** — no candidate passed the acceptance checks.

Press **Q** or **Esc**, or close the preview, to stop and release the camera.
Frames are processed locally and are not saved automatically.

Press **E** while the label is green to extract writing from the current frame.
This explicitly saves five images in a new folder under
`results/extracted wrting/board 1/`, then `board 2/`, and so on (continuing after
the highest existing number):

1. `step_1_detected_whiteboard.png` — original frame with the detected board outlined.
2. `step_2_flattened_board.png` — board straightened using a perspective transform.
3. `step_3_normalized_lighting.png` — grayscale board with uneven lighting reduced; OCR reads this image.
4. `step_4_extracted_writing.png` — thresholded writing in black on white.
5. `step_5_writing_regions.png` — boxes around candidate writing regions.

The terminal prints the output folder. Extraction uses the original frame resolution.
After saving the images, E also runs local macOS OCR, prints the recognized text
in the terminal, and saves `recognized_text.txt` in the same folder. If it finds
no readable text it says so. OCR errors leave the extracted images intact and
the camera continues. Check that the green outline matches the actual board
before extracting; handwriting and math recognition can be imperfect.

OCR uses [Apple Vision](https://developer.apple.com/documentation/vision/vnrecognizetextrequest)
locally, with no API key or image upload. The Swift helper is compiled into
`__pycache__` on first use, requiring Apple's command-line tools (`xcode-select
--install` if missing). The camera preview pauses during extraction/OCR and
resumes afterward. The OCR backend currently supports macOS only.

Press **S** to save a raw camera frame in `data/camera_samples/` for debugging.
Neither E nor S uploads the images. Without these key presses, frames are not saved.

Use `--camera 1` to try another camera. If access is denied on macOS, enable
camera access for your terminal or IDE in System Settings → Privacy & Security → Camera.

The preview retries missing frames for five seconds instead of exiting on the
first dropped frame. During startup or an interruption it shows “Waiting for
camera frames” and resumes detection when frames return. Q/Esc still works
while waiting. For a camera that takes longer to start:

```bash
python3 live_camera.py --frame-timeout 15
```

If it still times out, close other camera apps, check the camera connection,
and try `--camera 1`. A timeout reports the camera index and retry duration.

Detection uses `jairon.py`'s existing edges, color, and quadrilateral scoring, not a
trained whiteboard classifier. Windows, screens, and bright rectangular objects
can still cause false positives; partial boards can be missed. Keep the board's
frame visible. The green label is a heuristic decision, not a probability.

The detector now requires a minimum overall score, a mostly light and
low-saturation interior, support on every border, and border contrast. It no
longer returns the best rectangle as a fallback when those checks fail.

To recover faint and wooden frames, the detector checks contrast against the
frame itself, scores the interior without the frame, and ranks surface quality
before shortlisting candidates. If the first pass fails, it retries with more
sensitive edges and then a smaller, 480-pixel view. Every attempt uses the same
acceptance thresholds; weak candidates are still rejected.

Earlier acceptance-tuning validation on all 46 supplied photos (19 JPG/PNG and 27 HEIC):

| Maximum input dimension | Before | After |
| --- | --- | --- |
| 640 pixels (camera default) | 34/46 (74%) | 40/46 (87%) |
| 1200 pixels (photo pipeline) | 28/46 (61%) | 40/46 (87%) |

No previously accepted photo became rejected. The current detector accepts
22/27 HEIC photos at both resolutions. The six remaining rejected photos are
`IMG_2629`, `IMG_2632`, `IMG_2639`, `IMG_2640`, `IMG_2641`, and `alana_angled`;
these have clipped or difficult-to-see borders.

Subsequent broad-dark-region checks reject pane/screen-like areas inside a
candidate after removing thin writing strokes. At 640 pixels this changes
acceptance from 40/46 to 38/46 (`alana_far` and `moises_02_far` are now rejected).
See `results/jairon_surface_check/`. The attached door crop and the actual monitor
have not been tested as local raw images; selecting a smaller door panel remains
a known possible bypass. Use S to capture these real failures for further testing.

These are **candidate acceptance counts on the development dataset**, not
accuracy scores on held-out photos. Visual inspection still shows oversized or
partial outlines and a projector screen selected in `DSC02443` at 1200 pixels.
Five reviewed board-free crops stay rejected at both sizes, and the three
synthetic negative scenes (plain wall, black monitor, windowed door) stay
rejected in the regression tests. This small negative set does not establish
real-world precision.

Per-photo before/after results and annotated contact sheets are in
`results/jairon_improved/comparison.csv` and `results/jairon_improved/review_*.jpg`.
On this machine, median detection time was 130 ms at 640 pixels and 281 ms at
1200 pixels. Difficult scenes reached 1.2 and 2.5 seconds respectively; retries
can slow the camera preview.

This trades some distant, glared, and incomplete-board detections for fewer
false positives. Bright screens or framed wall panels can still resemble a
whiteboard. Real camera photos of the offending objects are needed to measure
performance on those cases.

Run the regression checks from this folder:

```bash
python3 -m unittest -v test_detection.py
```

## Process all photos, including HEIC

The project `.venv` now includes `pillow-heif`. If using another existing Python
environment, install the decoder there with
`python3 -m pip install pillow-heif==1.9.0`. The dependency is also listed in the
root `requirements.txt` for new installations.

From `prototypes/Jairon`:

```bash
source ../../.venv/bin/activate
python3 jairon.py ../../data/phone_photos ../../results/jairon_all_photos
```

The batch loader discovers JPG, JPEG, PNG, HEIC, and HEIF extensions regardless
of case. It reads HEIC/HEIF directly using the
[pillow-heif Pillow plugin](https://pillow-heif.readthedocs.io/en/stable/pillow-plugin.html),
handles orientation, and converts RGB to OpenCV's BGR format. Originals are not
modified, and no intermediate JPEG conversion is required. Corrupt files get
an `unreadable file` note in the summary; a missing decoder reports an install
instruction instead of silently excluding HEIC files.

Verified all **46 photos** decoded, including **27 HEIC photos**. The original
batch results in `results/jairon_all_photos/` predate the acceptance improvements;
the latest detection comparison is in `results/jairon_improved/`. Rerun the
command above to regenerate flattened boards and writing regions with the
current detector.

Run both detection and file-loading tests from this folder:

```bash
python3 -m unittest discover -p 'test_*.py' -v
```

The preview updates after each detection. For a faster update rate, try
`--max-size 480`; smaller images may miss distant boards. The displayed detection
time helps judge performance on your computer.

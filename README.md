# Spot Reads the Board

A Boston Dynamics Spot robot looks at a classroom whiteboard, finds it, flattens it to a straight-on view, and reads what is written on it.

Group project for CS 4190/5190 Computer Vision at Cal Poly Pomona (Fall 2026).

**[Watch the demo video (with Spot)](https://drive.google.com/file/d/1bykgLJWXtbQPesSHDFlup8vyMRNY3q08/view)**

![Pipeline on a real classroom photo](docs/images/pipeline_steps.jpg)

## How it works

```
camera frame → 1. find the board → 2. flatten it → 3. fix the lighting → 4. find the writing → 5. read the text (OCR)
```

| Step | Method |
|---|---|
| 1. Find the board | Edges + contours, then pick the four-sided shape that is the whitest inside (optional YOLOv8 segmentation model first) |
| 2. Flatten | 4-point homography warp |
| 3. Fix the lighting | Divide by an estimate of the background light |
| 4. Find the writing | Adaptive threshold + dilation into line boxes |
| 5. Read the text | Tesseract on each text region, or Apple Vision on the live camera |

## Results

Real classroom photos taken by the team on campus:

![Starter vs whitest shape vs final, on real photos](docs/images/real_detector_comparison.jpg)

| Detector | Real photos (19) | Synthetic test photos (16) |
|---|---|---|
| Starter: fixed Canny, biggest shape | — | 11/16 |
| Whitest-shape detector (Mazen) | 12/19 | **15/16** (30/32 on unseen photos) |
| + color edges, Hough lines, edge checks (Alana) | **17/19** | 13/16 |
| Live-camera version with stricter checks (Jairon) | 40/46 accepted, 130 ms per frame | 8/16 |

The synthetic photos come from `make_test_photos.py`, which renders boards with known corners and ink so each step can be scored exactly (`python evaluate.py <pipeline.py>`). Real photos are harder: walls, projector screens, and windows are also white, so the later versions give up a few synthetic wins to make fewer mistakes on real rooms.

**On Spot:** board detection runs live on Spot's camera (see the video). Text reading on Spot has not been tested yet.

**OCR:** on the top photo, Tesseract reads "Whiteboard" and "Notes" correctly but reads "Scan" as "Sean". Handwriting is still the weak spot.

**YOLO:** the segmentation model was trained on only 13 synthetic photos, so it is optional and the CV detector is the fallback.

**Still fails:** glass boards with glare from ceiling lights. No version finds the board in this photo:

![Glass board with glare](docs/images/still_fails_glass_glare.jpg)

## Run it

```bash
pip install -r requirements.txt

# make the 16 test photos + ground truth (~30 s)
python make_test_photos.py data/synthetic

# run a pipeline on a folder of photos
python whiteboard_starter.py data/synthetic results
python prototypes/mazen/mazen_pipeline.py data/synthetic results_mazen

# score a pipeline against ground truth
python evaluate.py prototypes/mazen/mazen_pipeline.py
```

Live camera (macOS, Apple Vision OCR):

```bash
cd prototypes/Jairon
python3 live_camera.py          # press E to extract and read the board, Q to quit
python3 -m unittest discover -p 'test_*.py'
```

OCR in the photo pipeline needs Tesseract (`brew install tesseract` and `pip install pytesseract`). The YOLO detector needs `pip install ultralytics` and trained weights (`prototypes/mazen/train_whiteboard_seg.py`); without them it falls back to the CV detector.

## Repo layout

```
whiteboard_starter.py          shared baseline (Mini 1)
make_test_photos.py            synthetic photos + ground truth
evaluate.py                    scores any pipeline against ground truth
prototypes/mazen/              whitest-shape detector; OCR step + YOLO detector (Jimmy)
prototypes/alana/              detection tuned for real photos
prototypes/Jairon/             live camera, Apple Vision OCR, tests
datasets/whiteboard-seg/       YOLO segmentation data (from the synthetic photos)
docs/                          figures, week-1 bake-off notes
```

## Team

| Member | Part |
|---|---|
| Mazen Fraihat | Project setup, starter pipeline, test-photo generator, evaluator, whitest-shape detector |
| Alana Dubie | Board detection on real photos |
| Jairon Caicedo | Live camera, Apple Vision OCR, running it on Spot |
| Hung Anh (Jimmy) Ho | Tesseract OCR, YOLOv8 segmentation detector |
| Moises A. Santander | Problem breakdown, results, final report |

## Photo naming (for new photos)

```
name_##_tags.jpg     e.g. mazen_02_angle45_glare.jpg
```

Tags: `straight`, `angle30`, `angle45`, `angle60`, `close`, `far`, `glare`, `dim`, `messy`, `clean`, `colored`, `partial`, `clutter`. Photos live in the shared Drive folder, not in git.

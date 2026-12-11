# Spot Reads the Board

A Boston Dynamics Spot robot looks at a classroom whiteboard, finds it, flattens it to a straight-on view, and reads what is written on it.

Group project for CS 4190/5190 Computer Vision at Cal Poly Pomona (Fall 2026).

**[Watch the demo video (with Spot)](https://drive.google.com/file/d/1bykgLJWXtbQPesSHDFlup8vyMRNY3q08/view)** · [Mini-project report (PDF)](docs/miniproject_report_mazen.pdf)

![Pipeline steps](docs/images/pipeline_steps.jpg)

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

We could not label real photos by hand, so we built a generator that renders fake whiteboard photos with the exact board corners and the exact ink known (different angles, distances, glare, dim rooms, clutter). A board counts as found if its corners are off by less than 30 px on a 1200 px image.

| Detector | Test photos (16) | Real photos |
|---|---|---|
| Starter: fixed Canny, biggest shape | 11/16 | — |
| Whitest-shape detector (Mazen) | **15/16** (30/32 on unseen photos) | 12/19 |
| + color edges, Hough lines, edge checks (Alana) | 13/16 | **17/19** |
| Live-camera version with stricter checks (Jairon) | 8/16 | 40/46 accepted, 130 ms per frame |

The later versions trade a few fake-photo wins for fewer mistakes on real photos (walls, projector screens, windows). Run `python evaluate.py <pipeline.py>` to reproduce the test-photo column.

![Starter vs whitest-shape detector](docs/images/detector_comparison.jpg)

**On Spot:** board detection runs live on Spot's camera (see the video). Text reading on Spot has not been tested yet.

**Still open:** glare hides some writing (ink recall drops to 0.87–0.97 under bright spots), and the YOLO model was trained on only 13 fake photos.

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
make_test_photos.py            fake photos + ground truth
evaluate.py                    scores any pipeline against ground truth
prototypes/mazen/              whitest-shape detector; OCR step + YOLO detector (Jimmy)
prototypes/alana/              detection tuned for real photos
prototypes/Jairon/             live camera, Apple Vision OCR, tests
datasets/whiteboard-seg/       YOLO segmentation data (from the fake photos)
docs/                          report, figures, week-1 bake-off notes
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

"""
Spot Whiteboard - Mini 1 starter prototype (conventional CV, no ML)
Pipeline: detect board -> flatten (homography) -> reduce glare -> find writing

Usage:
    pip install -r requirements.txt
    python whiteboard_starter.py data/phone_photos results

Each photo produces 4 images in results/:
    <name>_1_edges.jpg    Canny edges used to find the board
    <name>_2_board.jpg    detected board outline (green)
    <name>_3_flat.jpg     board flattened to a straight-on view
    <name>_4_writing.jpg  boxes around detected writing (red)
plus results/summary.csv with one row per photo (bring this to the meeting).

To improve a step: copy this file to prototypes/<yourname>/ and change ONE function.
"""
import sys, os, glob, csv
from pathlib import Path
from itertools import combinations   # ADDED: for pairing up lines in line_candidates
import cv2
import numpy as np


def order_corners(pts):
    """Order 4 points: top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype("float32")
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype="float32")


# STEP 1 - Detect the board   *** MAZEN'S IMPROVEMENT: "whitest big quad" ***
#
# Why the starter fails:
#   (a) fixed Canny thresholds (50/150) miss the frame in dim rooms      -> "not found"
#   (b) the 15%-of-image area rule throws away boards seen from far away -> "not found"
#   (c) it takes the BIGGEST 4-sided shape, so a far board loses to the
#       wall around it                                                    -> wrong quad
# Fix:
#   1. CLAHE + auto-Canny: thresholds follow the image's own brightness
#   2. collect EVERY convex 4-sided shape >= 3% of the image, nested ones too
#   3. score each one by how white its inside is (bright + unsaturated),
#      because a whiteboard is the whitest flat thing in a classroom
#   4. among near-ties (within 6%), keep the largest -> the whole board,
#      not a box someone drew on it
#
# ADDED (ALANA) - Why "whitest" alone still fails on real photos:
#   (d) walls, projector screens and window glass are also bright and unsaturated, so the
#       largest "tie" swallows the board plus the wall/window/stand around it
#   (e) when the frame touches the stand/tray/wall, findContours merges them into one blob
#       and the true board rectangle is never even a candidate
# ADDED (ALANA) - Fix (steps 1-4 are kept):
#   5. more candidate sources: thin edges, heavily-dilated edges, a bright-region mask,
#      and Hough-line quads (no contours needed)
#   6. reject implausible quads (bad angles, extreme foreshortening, ~whole photo)
#   7. score = edge support x contrast x whiteness. A real board edge (a) lies on a real edge
#      running along that side and (b) has DIFFERENT material on each side. Lines through
#      the writing or the middle of a wall fail (b): board is on both sides.
#   8. require absolute surface/border checks; return no board if all candidates fail
#      (the former fallback was too permissive for live camera use)
#
# ADDED (ALANA, round 2) - Why the full board still lost on alana_clean_01 / alana_clean_lots_writting:
#   (f) quads built from DILATED edge blobs sit ~5-10 px outside the real frame, but edge_support only
#       looks +-3 px, so the true board scored low while a small box inside the writing (letters make
#       lots of edges) scored higher. Mazen's quad was right, it just got no credit for it.
#   (g) cream wall vs grey-blue board is almost the same GRAY brightness, so gray-only edges miss the
#       frame in alana_clean_01. Color (LAB a/b) separates them easily.
# ADDED (ALANA, round 2) - Fix:
#   9.  color edges: Canny on LAB a and b too, merged with the gray edges
#   10. refine_quad: before scoring, slide every side (and tilt it a little) onto the nearest real edge,
#       then re-intersect the sides. Fixes (f) for every candidate source.
#   11. side_contrast now measures LAB color difference (not just gray), fixes (g)
#   12. grow step: if a bigger quad that CONTAINS the winner is nearly as well supported and just as
#       white inside, take the bigger one (the winner was a box inside the board). Set GROW = False to turn off.

MIN_AREA = 0.03      # board must cover at least 3% of the photo
TIE = 0.97           # CHANGED: was 0.94 (within 6%); candidates within 3% of the best score count as ties
MAX_AREA = 0.90      # ADDED: ...and not essentially the whole photo
# Absolute acceptance thresholds for live presence detection.
MIN_BOARD_SCORE = 0.22
MIN_BOARD_PURITY = 0.38
MIN_BOARD_MEAN_EDGE = 0.65
MIN_BOARD_SIDE_EDGE = 0.32
MIN_BOARD_CONTRAST = 0.50
PRE_SUPPORT = 0.20   # ADDED: drop hopeless candidates early (keeps ranking fast)
MAX_LINES = 10       # ADDED: keep the N longest horizontal and N longest vertical lines
CONTRAST_REF = 0.05  # ADDED: side contrast (0..1) that counts as a "full" board edge. TUNE THIS first

REFINE_R = 12        # ADDED (round 2): refine_quad slides each side up to +-this many px to find the real edge
MAX_REFINE = 150     # ADDED (round 2): refine at most this many candidates (largest first) to keep it fast
COLOR_PCT = 94       # ADDED (round 2): color Canny keeps the strongest 6% of color gradients
COLOR_MIN_GRAD = 24  # ADDED (round 2): ...but never below this gradient strength (stops noise edges on flat photos)
GROW = True          # ADDED (round 2): prefer a bigger quad that contains the winner (see find_board)
GROW_SUPPORT = 0.8   # ADDED (round 2): bigger quad needs >= 80% of the winner's mean edge support
GROW_PURITY = 0.9    # ADDED (round 2): ...and must be >= 90% as white inside (stops it swallowing wall/windows)
GROW_MIN_SIDE = 0.4  # ADDED (round 2): ...and its weakest side still needs this much edge support


def auto_canny(gray, sigma=0.33):
    """Canny with thresholds set from the median brightness (adapts to dim/bright rooms)."""
    v = float(np.median(gray))
    return cv2.Canny(gray, int(max(0, (1 - sigma) * v)), int(min(255, (1 + sigma) * v)))


# ADDED (round 2): Canny for a color channel. LAB a/b are nearly flat, so a median-based threshold is useless;
#                  use the gradient strength itself instead (keep the strongest ~6% of pixels).
def color_canny(ch):
    """Returns (edges, gx, gy) for one uint8 channel."""
    blur = cv2.GaussianBlur(ch, (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    hi = max(float(np.percentile(np.abs(gx) + np.abs(gy), COLOR_PCT)), COLOR_MIN_GRAD)
    return cv2.Canny(blur, 0.5 * hi, hi), gx, gy


# ADDED (round 2): split edge pixels by direction. An edge whose gradient points up/down is a horizontal-ish edge
#                  (top/bottom of a board), left/right gradient = vertical-ish edge. Replaces the slow per-point
#                  gradient check in edge_support, and lets refine_quad score thousands of tries quickly.
def split_edges(edge, gx, gy):
    on = edge > 0
    vert_grad = np.abs(gy) >= np.abs(gx)
    return on & vert_grad, on & ~vert_grad          # (horizontal-ish edges, vertical-ish edges)


def quad_candidates(edges, img_area, extra=True):
    """Every convex quadrilateral outline in the edge map (outer AND nested contours)."""
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA * img_area:
            continue
        hull = cv2.convexHull(c)
        # ADDED: extra=True also tries the raw contour (the hull can swallow the stand/tray/chairs)
        #        and more tolerances. extra=False is Mazen's original (hull only, 3 tolerances).
        shapes = (c, hull) if extra else (hull,)
        epss = (0.01, 0.015, 0.02, 0.03, 0.04, 0.06) if extra else (0.01, 0.02, 0.04)
        for shape in shapes:
            for eps in epss:
                approx = cv2.approxPolyDP(shape, eps * cv2.arcLength(shape, True), True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quads.append(approx.reshape(4, 2))
                    break
    return quads


# ADDED: candidate source that does not depend on contours. Builds quads from line intersections,
#        so the board is found even when its frame is merged with the stand/tray/wall in the edge map.
def line_candidates(thin, shape):
    """Quads from Hough lines: pick 2 near-horizontal + 2 near-vertical lines, intersect them."""
    h, w = shape[:2]
    m = max(h, w)
    segs = cv2.HoughLinesP(thin, 1, np.pi / 180, 60,
                           minLineLength=int(0.12 * m), maxLineGap=int(0.02 * m))
    if segs is None:
        return []

    # merge collinear segments into lines. horizontal: y = tan(ang)*(x - w/2) + off
    #                                      vertical:   x = tan(ang)*(y - h/2) + off
    horiz, vert = [], []                                   # each entry: [angle, offset, total_length]
    # Accept both (N, 1, 4) and (N, 4) OpenCV line arrays.
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        L = float(np.hypot(dx, dy))
        if abs(dx) >= abs(dy):
            if dx < 0:
                dx, dy = -dx, -dy
            ang = float(np.arctan2(dy, dx))
            off = (y1 + y2) / 2 - np.tan(ang) * ((x1 + x2) / 2 - w / 2)
            bucket = horiz
        else:
            if dy < 0:
                dx, dy = -dx, -dy
            ang = float(np.arctan2(dx, dy))
            off = (x1 + x2) / 2 - np.tan(ang) * ((y1 + y2) / 2 - h / 2)
            bucket = vert
        if abs(ang) > np.radians(40):                      # skip diagonals
            continue
        for ln in bucket:
            if abs(ln[0] - ang) < np.radians(3) and abs(ln[1] - off) < 0.015 * m:
                tot = ln[2] + L
                ln[0] = (ln[0] * ln[2] + ang * L) / tot
                ln[1] = (ln[1] * ln[2] + off * L) / tot
                ln[2] = tot
                break
        else:
            bucket.append([ang, off, L])

    horiz = sorted(sorted(horiz, key=lambda l: -l[2])[:MAX_LINES], key=lambda l: l[1])
    vert = sorted(sorted(vert, key=lambda l: -l[2])[:MAX_LINES], key=lambda l: l[1])

    def hline(l):                                          # A x + B y + C = 0
        a = np.tan(l[0])
        return (a, -1.0, l[1] - a * w / 2)

    def vline(l):
        a = np.tan(l[0])
        return (1.0, -a, a * h / 2 - l[1])

    def cross(l1, l2):
        M = np.array([[l1[0], l1[1]], [l2[0], l2[1]]])
        if abs(np.linalg.det(M)) < 1e-9:
            return None
        return np.linalg.solve(M, [-l1[2], -l2[2]])

    quads = []
    for top, bottom in combinations([hline(l) for l in horiz], 2):
        for left, right in combinations([vline(l) for l in vert], 2):
            pts = [cross(top, left), cross(top, right), cross(bottom, right), cross(bottom, left)]
            if any(p is None for p in pts):
                continue
            q = np.array(pts, dtype="float32")
            if q[:, 0].min() < -0.05 * w or q[:, 0].max() > 1.05 * w or \
               q[:, 1].min() < -0.05 * h or q[:, 1].max() > 1.05 * h:
                continue                                   # corners way outside the photo
            quads.append(q)
    return quads


def whiteness(quad, gray, sat, pct=50):
    """Median brightness x (1 - mean saturation) inside the quad."""
    # CHANGED: `pct` picks which brightness percentile to use; the default 50 is the median, i.e. the original behavior.
    #          rank_quads uses pct=20 so a quad that includes dark stuff (windows, chairs, stand) scores lower.
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    inside = mask > 0
    return float(np.percentile(gray[inside], pct)) * (1 - float(sat[inside].mean()) / 255)


# ADDED: geometry sanity check, drops quads that can't be a board seen by a phone/robot camera
def plausible(q, shape):
    """Convex, sensible size, sane angles, no extreme foreshortening."""
    h, w = shape[:2]
    if not cv2.isContourConvex(q.astype(np.int32)):
        return False
    area = cv2.contourArea(q)
    if not (MIN_AREA * h * w <= area <= MAX_AREA * h * w):
        return False
    sides = [float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4)]
    if min(sides) < 0.05 * max(h, w):
        return False
    for a, b in ((0, 2), (1, 3)):                    # opposite sides shouldn't differ wildly
        if max(sides[a], sides[b]) / max(min(sides[a], sides[b]), 1e-6) > 3.5:
            return False
    ar = ((sides[0] + sides[2]) / 2) / ((sides[1] + sides[3]) / 2)
    if not (0.4 < ar < 8):
        return False
    for i in range(4):                               # interior angles
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cosang = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        if not (40 < np.degrees(np.arccos(np.clip(cosang, -1, 1))) < 140):
            return False
    return True


# ADDED: a real board has strong edges along all 4 sides; a quad cutting across wall/glass doesn't.
#        An edge only counts if its direction matches the side (gradient perpendicular to the side),
#        so a desk, window frame or screen edge that merely crosses the side doesn't count.
# CHANGED (round 2): takes the two direction maps (hmap, vmap = edges dilated +-3 px, from rank_quads) instead of
#        thin/gx/gy. Same idea (+-3 px, edge must run along the side), but one lookup per point, so
#        refine_quad can call it thousands of times.
def side_hit(p0, p1, hmap, vmap):
    """Fraction of points along p0->p1 that sit on an edge running along that side. Outside the image = unsupported."""
    h, w = hmap.shape
    d = p1 - p0
    L = float(np.hypot(d[0], d[1]))
    if L < 1:
        return 0.0
    emap = hmap if abs(d[0]) >= abs(d[1]) else vmap        # near-horizontal side -> horizontal-ish edges
    n = int(max(20, L / 4))
    t = np.linspace(0, 1, n)
    xs = np.round(p0[0] + d[0] * t).astype(int)
    ys = np.round(p0[1] + d[1] * t).astype(int)
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    hit = np.zeros(n, bool)
    hit[ok] = emap[ys[ok], xs[ok]]
    return float(hit.mean())


def edge_support(q, hmap, vmap):
    """For each side, the fraction of points along it that sit on a real edge running ALONG that side (+-3 px)."""
    return [side_hit(q[i], q[(i + 1) % 4], hmap, vmap) for i in range(4)]


# ADDED (round 2): snap a candidate onto the real frame. Quads from dilated blobs sit a few px off the true edge
#        (and approxPolyDP rounds corners), so for each side: (1) slide it sideways up to REFINE_R px to the offset
#        with the most edge support, (2) tilt it a little by moving each end +-2 px on its own, (3) rebuild the
#        corners by intersecting neighboring sides. Smallest move wins ties, so already-good quads don't drift.
def refine_quad(q, hmap, vmap, R=REFINE_R):
    sides = []
    for i in range(4):
        p0, p1 = q[i].astype(float), q[(i + 1) % 4].astype(float)
        d = p1 - p0
        L = float(np.hypot(d[0], d[1]))
        if L < 1:
            return q
        n = np.array([-d[1], d[0]]) / L
        best, s0 = side_hit(p0, p1, hmap, vmap), 0
        for s in sorted(range(-R, R + 1, 2), key=abs):          # coarse: slide the whole side
            if s == 0:
                continue
            hh = side_hit(p0 + s * n, p1 + s * n, hmap, vmap)
            if hh > best + 1e-9:
                best, s0 = hh, s
        a0, b0 = 0, 0
        tilts = sorted(((a, b) for a in range(-2, 3) for b in range(-2, 3)), key=lambda ab: abs(ab[0]) + abs(ab[1]))
        for a, b in tilts:                                      # fine: move each end separately
            if a == 0 and b == 0:
                continue
            hh = side_hit(p0 + (s0 + a) * n, p1 + (s0 + b) * n, hmap, vmap)
            if hh > best + 1e-9:
                best, a0, b0 = hh, a, b
        sides.append((p0 + (s0 + a0) * n, p1 + (s0 + b0) * n))

    def cross2(u, v):
        return u[0] * v[1] - u[1] * v[0]

    out = []
    for i in range(4):                                          # corner i = side i-1 meets side i
        pa, pb = sides[i - 1]
        pc, pd = sides[i]
        r, s = pb - pa, pd - pc
        den = cross2(r, s)
        if abs(den) < 1e-6 * (np.linalg.norm(r) * np.linalg.norm(s) + 1e-9):
            return q                                            # near-parallel, give up
        t = cross2(pc - pa, s) / den
        out.append(pa + t * r)
    out = np.array(out, dtype="float32")
    if np.abs(out - q).max() > 2 * R + 10:                      # ran away, keep the original
        return q
    return out


# ADDED: the fix for quads through the writing / middle of the wall. Edge support only asks "is there an edge here?",
#        this asks "is it a BOARD edge?": the brightness just inside a side must differ from just outside it.
#        A side through the writing has white board on both sides -> contrast ~0. Frame/wall -> clearly > 0.
# CHANGED (round 2): compares LAB color (not gray), so a cream wall next to a grey-blue board counts as a real edge
#        even when both are equally bright. `lab` = blurred LAB image as float32 (h, w, 3).
def side_contrast(q, lab, off=6):
    """Per side: median color difference (0..1) between `off` px inside and `off` px outside the line."""
    h, w = lab.shape[:2]
    c = q.mean(0)                                          # quad center, to tell which way is "outside"
    out = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        L = float(np.linalg.norm(d))
        n = np.array([-d[1], d[0]]) / (L + 1e-9)           # unit normal of this side
        if (p0 + d / 2 - c) @ n < 0:
            n = -n                                         # make it point away from the center
        pts = p0 + np.outer(np.linspace(0.05, 0.95, max(20, int(L / 4))), d)

        def sample(s):                                     # LAB color at distance s along the normal
            xy = np.round(pts + s * n).astype(int)
            xy[:, 0] = xy[:, 0].clip(0, w - 1)
            xy[:, 1] = xy[:, 1].clip(0, h - 1)
            return lab[xy[:, 1], xy[:, 0]]

        inside = np.mean([sample(-k) for k in (off, off + 2, off + 4)], 0)
        outside = np.mean([sample(k) for k in (off, off + 2, off + 4)], 0)
        frame = np.mean([sample(k) for k in (-2, 0, 2)], 0)
        # A thin dark/wooden frame can separate a board from a similarly colored
        # wall. Compare against the frame too, not just material beyond it.
        boundary = float(np.median(np.linalg.norm(inside - outside, axis=1)))
        ridge = float(np.median(np.linalg.norm(inside - frame, axis=1)))
        out.append(max(boundary, ridge) / 255)
    return out


# ADDED: the candidate collection + scoring that used to live inside detect_board, split out so
#        debug_candidates() can reuse it. Same steps as the original, plus the additions above.
def rank_quads(img, sensitive=False):
    """All plausible quads, best first: (score, quad, side_support, purity, contrast_factor). Also returns the edge map."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)   # boost contrast in dim rooms
    blur = cv2.GaussianBlur(eq, (5, 5), 0)
    thin = auto_canny(blur)
    # Retry faint frames separately: merging these edges into the first pass
    # can join a valid outline to wall texture or furniture.
    if sensitive:
        thin |= cv2.Canny(blur, 20, 60)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)                        # ADDED: gradients, for edge direction
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    edges = cv2.dilate(thin, np.ones((5, 5), np.uint8), iterations=2)      # close gaps in the frame

    # ADDED (round 2): color edges (LAB a, b) + direction maps for edge_support / refine_quad
    lab8 = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab = cv2.GaussianBlur(lab8, (5, 5), 0).astype(np.float32)             # for side_contrast
    h_raw, v_raw = split_edges(thin, gx, gy)
    thin_c = np.zeros_like(thin)                                           # color edges only
    for ch in (1, 2):
        e, cgx, cgy = color_canny(lab8[..., ch])
        thin_c |= e
        hh, vv = split_edges(e, cgx, cgy)
        h_raw |= hh
        v_raw |= vv
    thin_all = thin | thin_c                                               # gray + color edges, un-dilated
    k7 = np.ones((7, 7), np.uint8)                                         # +-3 px tolerance
    hmap = cv2.dilate(h_raw.astype(np.uint8), k7) > 0
    vmap = cv2.dilate(v_raw.astype(np.uint8), k7) > 0

    # ADDED: extra candidate sources
    light = cv2.dilate(thin, np.ones((3, 3), np.uint8))                    # barely closes gaps, merges less
    cedge = cv2.dilate(thin_c, np.ones((5, 5), np.uint8))                  # ADDED (round 2): color edges as a source
    _, bright = cv2.threshold(cv2.GaussianBlur(gray, (9, 9), 0), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)         # bright regions (board is one of them)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # bridge holes from writing

    img_area = img.shape[0] * img.shape[1]
    raw = []
    for m in (light, edges, bright, cedge):                                # ADDED: was just `edges`
        raw += quad_candidates(m, img_area)
    raw += line_candidates(thin_all, img.shape)                            # ADDED: Hough-line quads (no contours needed)

    # ADDED (round 2): geometry check + drop near-duplicates BEFORE the (slower) refinement, largest first, capped
    uniq = []
    for q in raw:
        q = order_corners(q)
        if plausible(q, img.shape):
            uniq.append(q)
    uniq.sort(key=lambda q: -cv2.contourArea(q))
    cand0 = []
    for q in uniq:
        if not any(np.abs(q - f).max() < 8 for f in cand0):
            cand0.append(q)
        if len(cand0) >= MAX_REFINE:
            break

    # ADDED: cheap checks first (geometry, edge support, contrast), the expensive whiteness only for the survivors
    cand = []
    for q in cand0:
        r = refine_quad(q, hmap, vmap)                                     # ADDED (round 2): snap onto the real edges
        if not plausible(r, img.shape):
            r = q
        sup = edge_support(r, hmap, vmap)
        if float(np.mean(sup)) < PRE_SUPPORT:
            continue
        con = sorted(side_contrast(r, lab))
        cf = float(np.clip(np.mean(con[:2]) / CONTRAST_REF, 0.2, 1.0))     # two weakest sides, so ONE low-contrast side
                                                                           # (board vs similar-colored wall) doesn't sink the board
        core = float(np.mean(sup)) * (0.5 + 0.5 * min(sup)) * cf           # all 4 sides on edges AND separating board from not-board
        # Score the writing surface, excluding the frame. Do this BEFORE the
        # shortlist so high-contrast furniture cannot crowd out a pale board.
        inner = r.mean(0) + 0.90 * (r - r.mean(0))
        pure = whiteness(inner, gray, sat, 20) / 255.0
        cand.append((core * pure, r, sup, pure, cf))
    cand.sort(key=lambda c: -c[0])

    quads = []
    for c in cand:                                                         # skip near-duplicates, keep best 40
        if any(np.abs(c[1] - f[1]).max() < 12 for f in quads):
            continue
        quads.append(c)
        if len(quads) >= 40:
            break

    return quads, edges


# ADDED: Mazen's original pick, kept as the fallback. (steps 1-4 above, unchanged logic)
def mazen_pick(img, edges):
    """Whitest big quad from the dilated edge map. Returns corners or None."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    quads = quad_candidates(edges, img.shape[0] * img.shape[1], extra=False)
    if not quads:
        return None
    scores = [whiteness(q, gray, sat) for q in quads]
    best = max(scores)
    ties = [q for q, s in zip(quads, scores) if s >= 0.94 * best]          # Mazen's 6% ties
    board = max(ties, key=lambda q: cv2.contourArea(q.astype(np.float32)))
    return order_corners(board)


# ADDED (round 2): is `inner` (4 corners) inside `outer`? (6 px slack, refined corners are never pixel-perfect)
def contains(outer, inner, slack=6):
    poly = outer.reshape(-1, 1, 2).astype(np.float32)
    return all(cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= -slack for x, y in inner)


def surface_patch(img, quad):
    """Normalize the inside of a candidate without including its frame."""
    center = quad.mean(axis=0)
    inner = (center + 0.90 * (quad - center)).astype(np.float32)
    width = (np.linalg.norm(inner[1] - inner[0]) + np.linalg.norm(inner[2] - inner[3])) / 2
    height = (np.linalg.norm(inner[3] - inner[0]) + np.linalg.norm(inner[2] - inner[1])) / 2
    scale = 320 / max(width, height, 1)
    width, height = max(24, round(width * scale)), max(24, round(height * scale))
    destination = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(inner, destination)
    return cv2.warpPerspective(img, transform, (width, height))


def board_surface(img, quad):
    """Require a mostly light, neutral interior, excluding the frame itself.

    Relative brightness tolerates uneven illumination; an absolute floor keeps
    black screens and dark window panes from passing just because they are flat.
    This is a surface heuristic, not a semantic whiteboard classifier.
    """
    patch = surface_patch(img, quad)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    background = float(np.percentile(gray, 70))
    neutral = (hsv[..., 1] <= 65) & (gray >= max(80, 0.65 * background))
    if background < 110 or float(neutral.mean()) < 0.65:
        return False
    # Overall brightness can hide window panes or a dark monitor surrounded by
    # a white frame. Look for broad dark regions, rather than thin marker strokes.
    dark = (gray < max(65, 0.72 * background)).astype(np.uint8)
    diameter = max(3, round(min(gray.shape) * 0.025) | 1)
    dense = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(dense, connectivity=8)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if len(stats) > 1 else 0
    return largest / gray.size < 0.02 and float(dense.mean()) < 0.06


def accepted_board(candidate, img):
    """Absolute acceptance checks: ranking first does not imply a board exists."""
    score, quad, support, purity, contrast = candidate
    return (score >= MIN_BOARD_SCORE
            and purity >= MIN_BOARD_PURITY
            and float(np.mean(support)) >= MIN_BOARD_MEAN_EDGE
            and min(support) >= MIN_BOARD_SIDE_EDGE
            and contrast >= MIN_BOARD_CONTRAST
            and board_surface(img, quad))


# Only return a board when absolute checks pass; never invent a fallback detection.
def find_board(img):
    ranked = []
    h, w = img.shape[:2]
    scales = [1.0]
    if max(h, w) > 480:
        scales.append(480 / max(h, w))
    for scale in scales:
        small = img if scale == 1 else cv2.resize(
            img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        for sensitive in (False, True):
            candidates, edges = rank_quads(small, sensitive=sensitive)
            ranked = [candidate for candidate in candidates if accepted_board(candidate, small)]
            if ranked:
                break
        # A smaller view suppresses wall/carpet texture and reconnects thin
        # frames. Acceptance checks stay identical at every resolution.
        if scale != 1:
            ratio = np.array([w / small.shape[1], h / small.shape[0]], dtype=np.float32)
            ranked = [(s, q * ratio, sup, pure, cf) for s, q, sup, pure, cf in ranked]
            edges = cv2.resize(edges, (w, h), interpolation=cv2.INTER_NEAREST)
        if ranked:
            break
    if ranked:
        best = ranked[0][0]
        ties = [r for r in ranked if r[0] >= TIE * best]
        top_pure = max(r[3] for r in ties)                                 # ADDED: among ties, only those as white inside as the best
        ties = [r for r in ties if r[3] >= 0.95 * top_pure]                #        so "largest" can't pick one that includes dark stuff
        board = max(ties, key=lambda r: cv2.contourArea(r[1].astype(np.float32)))

        # ADDED (round 2): grow step. The winner can be a box INSIDE the real board (writing makes edges too).
        #   Take a bigger quad that contains it if that quad is almost as well supported, as white inside, and has
        #   no dead side. Repeats, so it can step outward more than once. Walls/windows fail the purity check.
        while GROW:
            area = cv2.contourArea(board[1].astype(np.float32))
            bigger = [r for r in ranked
                      if r is not board
                      and cv2.contourArea(r[1].astype(np.float32)) > 1.1 * area
                      and contains(r[1], board[1])
                      and float(np.mean(r[2])) >= GROW_SUPPORT * float(np.mean(board[2]))
                      and min(r[2]) >= GROW_MIN_SIDE
                      and r[3] >= GROW_PURITY * board[3]]
            if not bigger:
                break
            board = max(bigger, key=lambda r: r[0])

        return order_corners(board[1]), edges, True
    return None, edges, False


def detect_board(img):
    """Same (corners, edges) interface as the starter, so evaluate.py still works."""
    corners, edges, _ = find_board(img)
    return corners, edges


# ADDED: debugging aid. Draws the top candidates with their scores (green = chosen, orange = runners-up,
#        blue = Mazen's pick). Label: rank:score  min = weakest side support  c = contrast factor  w = whiteness
def debug_candidates(img, out_path, top=6):
    ranked, edges = rank_quads(img)
    vis = img.copy()
    for i, (s, q, sup, pure, cf) in enumerate(ranked[:top]):
        col = (0, 255, 0) if i == 0 else (0, 165, 255)
        cv2.polylines(vis, [q.astype(int)], True, col, 4 if i == 0 else 2)
        cv2.putText(vis, f"{i}:{s:.2f} min{min(sup):.2f} c{cf:.2f} w{pure:.2f}", tuple(q[0].astype(int) + [8, 28 + 26 * i]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    mz = mazen_pick(img, edges)
    if mz is not None:
        cv2.polylines(vis, [mz.astype(int)], True, (255, 0, 0), 2)         # blue = what Mazen's version would pick
    cv2.imwrite(out_path, vis)


# STEP 2 - Flatten the board (perspective warp / homography)
def flatten(img, corners):
    tl, tr, br, bl = corners
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    H = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, H, (w, h))


# STEP 3 - Reduce glare / uneven lighting (background division)
def normalize_lighting(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 51)  # estimate the board's lighting
    return cv2.divide(gray, background, scale=255)                              # flatten bright/dark spots


# STEP 4 - Find the writing (adaptive threshold + morphology)
def binarize(norm):
    """Ink pixels = 255, board = 0. evaluate.py scores this mask against ground truth."""
    return cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 25, 15)


def find_writing(norm, flat):
    binary = binarize(norm)
    merged = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7)))  # merge letters into lines
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = flat.copy()
    boxes = 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h > 300:                       # skip tiny specks
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
            boxes += 1
    return out, boxes


PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def list_photos(directory):
    """Find supported photos, including mixed-case iPhone HEIC/HEIF filenames."""
    return sorted(str(path) for path in Path(directory).iterdir()
                  if path.is_file() and path.suffix.lower() in PHOTO_EXTENSIONS)


def read_photo(path):
    """Load an upright uint8 BGR image without converting files on disk."""
    if Path(path).suffix.lower() not in {".heic", ".heif"}:
        return cv2.imread(str(path))
    try:
        from PIL import Image, ImageOps
        from pillow_heif import register_heif_opener
    except ImportError as error:
        raise RuntimeError(
            "HEIC photos require pillow-heif. Activate the project .venv or run "
            "python3 -m pip install pillow-heif==1.9.0 in your Python environment."
        ) from error
    register_heif_opener(thumbnails=False)
    try:
        with Image.open(path) as photo:
            # The plugin handles HEIF container rotation; transpose any remaining
            # EXIF orientation before converting Pillow's RGB to OpenCV's BGR.
            rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (OSError, ValueError) as error:
        print(f"[decode error] {path}: {error}")
        return None


def run(path, out_dir):
    """Run the full pipeline on one photo. Returns a summary row (dict)."""
    name = os.path.splitext(os.path.basename(path))[0]
    row = {"photo": name, "board_found": "", "writing_regions": "", "note": ""}
    img = read_photo(path)
    if img is None:
        print(f"[skip] can't read {path}")
        row["note"] = "unreadable file"
        return row
    scale = 1200 / max(img.shape[:2])         # resize for speed and consistent parameters
    img = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img

    corners, edges, _ = find_board(img)
    cv2.imwrite(f"{out_dir}/{name}_1_edges.jpg", edges)
    debug_candidates(img, f"{out_dir}/{name}_1b_candidates.jpg")   # ADDED: top candidates + scores
    if corners is None:
        print(f"[FAIL] {name}: board not found")
        row["board_found"] = "no"
        return row

    vis = img.copy()
    cv2.polylines(vis, [corners.astype(int)], True, (0, 255, 0), 4)
    cv2.imwrite(f"{out_dir}/{name}_2_board.jpg", vis)

    flat = flatten(img, corners)
    cv2.imwrite(f"{out_dir}/{name}_3_flat.jpg", flat)

    boxed, n = find_writing(normalize_lighting(flat), flat)
    cv2.imwrite(f"{out_dir}/{name}_4_writing.jpg", boxed)
    print(f"[OK]  {name}: board found, {n} writing regions")
    row.update(board_found="yes", writing_regions=n, note="")
    return row


if __name__ == "__main__":
    in_dir = sys.argv[1] if len(sys.argv) > 1 else "data/phone_photos"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "results"
    os.makedirs(out_dir, exist_ok=True)
    photos = list_photos(in_dir)
    if not photos:
        print(f"No photos found in {in_dir}/ - download them from the shared folder first.")
        sys.exit(1)

    try:
        rows = [run(p, out_dir) for p in photos]
    except RuntimeError as error:
        sys.exit(str(error))
    with open(f"{out_dir}/summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["photo", "board_found", "writing_regions", "note"])
        writer.writeheader()
        writer.writerows(rows)

    found = sum(r["board_found"] == "yes" for r in rows)
    print(f"\nDone: board found in {found}/{len(photos)} photos -> {out_dir}/ (see summary.csv)")

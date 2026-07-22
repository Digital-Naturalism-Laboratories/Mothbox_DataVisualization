#!/usr/bin/env python3
"""
MothViz — Mothbox patch mosaic visualizer
=========================================
A single tool (with an optional Gradio UI) that turns a folder of Mothbox-
processed insect patches into a packed mosaic: a vertical **bar**, a **radial**
spiral, or a **shape-packed** silhouette.

It understands the way the Mothbot pipeline organizes data, so it reads the
clustering and taxonomy that were *already* computed and stored in the
``*_botdetection.json`` files — no re-clustering, no torch/DINOv2 needed.

Mothbox data layout it parses
-----------------------------
    <dataset>/_processed/<Site>/<Deployment>/<night>/
        DEVICE_..._botdetection.json          ← one per raw photo, has "shapes"
        DEVICE_..._0_Mothbot_<model>.jpg      ← the patch crop referenced by a shape
        DEVICE_..._0_Mothbot_<model>_nobg.png ← optional transparent-background version

Each shape carries: patch_path, label, order/family/genus/species,
clusterID (float "cluster.seq"; -1 = unclustered noise), confidence_ID.

Features
--------
* Parses Mothbox `_processed` trees (also works on a plain folder of images).
* Sort by size, by perceptual **cluster**, or by **taxon** (order→…→species).
* Keep only **one representative image per cluster** (fast: picks the highest-
  confidence member) for a de-duplicated overview.
* Prefer the transparent **_nobg.png** version of each patch when available
  (optionally skip patches that don't have one).
* Three layouts: **bar** (fills bottom-up), **radial** (spiral from centre),
  **shape** (packs inside a base mask image / silhouette).

Usage
-----
    # launch the UI (default)
    python mothviz.py

    # prefill the data folder
    python mothviz.py --input "/path/to/dataset"

    # headless render (no UI) — handy for scripting/batch
    python mothviz.py --input "/path/to/dataset" --render --layout bar

Requirements
------------
    pip install Pillow numpy scipy
    pip install gradio      # only needed for the UI
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from dataclasses import dataclass, field
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, laplace

try:
    import gradio as gr
except ImportError:  # UI is optional; headless render still works.
    gr = None

# ── Constants ─────────────────────────────────────────────────────────────────
ALPHA_THRESHOLD = 50
IMAGE_EXTS      = {".png", ".webp", ".tif", ".tiff", ".jpg", ".jpeg"}
JSON_SUFFIXES   = ("_botdetection.json", "_humandetection.json")
NOBG_SUFFIX     = "_nobg.png"
TAXON_RANKS     = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]
UI_TAXON_RANKS  = ["order", "family", "genus", "species"]

# Radial/shape packing knobs (candidate spiral). Tuned for a balance of packing
# density and speed; the O(1) centre pre-check keeps a large candidate list cheap.
_CAND_CAP       = 200_000   # max candidate positions on the spiral
_CAND_WINDOW    = 1500      # how far the cursor may backtrack to fill gaps
_CAND_MAX_PROBE = 6000      # max expensive footprint checks before "no fit"


# ══════════════════════════════════════════════════════════════════════════════
# Data model + Mothbox loader
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Patch:
    """One classifiable patch, backed by its jpg and (optionally) its _nobg.png."""
    jpg_path:   Path
    nobg_path:  Path | None
    label:      str = ""
    cluster:    float | None = None          # raw clusterID ("cluster.seq"); -1 = noise
    confidence: float = 0.0                   # confidence_ID (or detection score)
    taxa:       dict = field(default_factory=dict)   # rank -> name (may be missing/None)
    _size:      int | None = None             # cached header pixel area (w*h)
    _opaque:    int | None = None             # cached opaque-pixel count (decodes alpha)
    _focus:     float | None = None           # cached focus score (variance of Laplacian)
    _q_key:     bool | None = None            # which prefer_nobg the quality scores are for

    @property
    def is_noise(self) -> bool:
        return self.cluster is None or self.cluster < 0

    @property
    def cluster_int(self) -> int | None:
        """Integer cluster id, or None for noise/unclustered."""
        return None if self.is_noise else int(self.cluster)

    @property
    def has_nobg(self) -> bool:
        return self.nobg_path is not None

    def render_path(self, prefer_nobg: bool) -> Path:
        """Which file to actually draw."""
        if prefer_nobg and self.nobg_path is not None:
            return self.nobg_path
        return self.jpg_path

    def taxon(self, rank: str) -> str | None:
        v = self.taxa.get(rank)
        return v if v else None

    def size(self) -> int:
        """Header-only pixel area (w*h). Fast: does not decode pixels."""
        if self._size is None:
            try:
                with Image.open(self.jpg_path) as im:
                    w, h = im.size
                self._size = int(w) * int(h)
            except Exception:
                self._size = 0
        return self._size

    def compute_quality(self, prefer_nobg: bool) -> None:
        """Decode the image once and cache two quality scores:
          * _opaque — number of non-transparent pixels (near-empty patches are low)
          * _focus  — variance of the Laplacian over the opaque region; low means
                      out-of-focus / a blurry smudge, high means crisp detail.
        Cached per prefer_nobg, since the nobg and jpg differ."""
        if self._focus is not None and self._q_key == prefer_nobg:
            return
        self._q_key = prefer_nobg
        try:
            im = Image.open(self.render_path(prefer_nobg)).convert("RGBA")
            opaque = np.asarray(im.split()[3]) > ALPHA_THRESHOLD
            self._opaque = int(opaque.sum())
            if self._opaque < 10:
                self._focus = 0.0
            else:
                gray = np.asarray(im.convert("L"), dtype=np.float32)
                self._focus = float(laplace(gray)[opaque].var())
        except Exception:
            self._opaque, self._focus = 0, 0.0


@dataclass
class ScanResult:
    patches: list[Patch]
    n_jsons: int
    n_nobg: int
    n_clusters: int
    n_noise: int
    taxa_counts: dict          # rank -> Counter of names
    source: str                # "mothbox" or "plain-folder"

    def summary(self) -> str:
        if not self.patches:
            return "No patches found."
        lines = []
        if self.source == "mothbox":
            lines.append(
                f"**{len(self.patches):,} patches** from {self.n_jsons:,} detection JSON files."
            )
            lines.append(
                f"- Clusters: **{self.n_clusters:,}** "
                f"(+ {self.n_noise:,} unclustered/noise)"
            )
        else:
            lines.append(
                f"**{len(self.patches):,} images** (plain folder — no Mothbox metadata)."
            )
        lines.append(f"- Transparent _nobg.png available for **{self.n_nobg:,}** of them.")
        orders = self.taxa_counts.get("order")
        if orders:
            top = ", ".join(f"{k} ({v:,})" for k, v in orders.most_common(6))
            lines.append(f"- Orders: {top}")
        return "\n".join(lines)


def _nobg_for(jpg_path: Path) -> Path | None:
    """Return the sibling _nobg.png for a patch jpg if it exists."""
    cand = jpg_path.with_name(jpg_path.stem + NOBG_SUFFIX)
    return cand if cand.is_file() else None


def scan_dataset(root: str | Path) -> ScanResult:
    """
    Walk a Mothbox dataset (or _processed tree, or a single night folder) and
    build Patch records from the *_botdetection.json / *_humandetection.json
    files. Falls back to scanning image files directly if no JSONs are found.
    """
    root = Path(root).expanduser()
    if not root.exists():
        return ScanResult([], 0, 0, 0, 0, {}, "mothbox")

    json_paths = [p for p in root.rglob("*.json")
                  if p.name.endswith(JSON_SUFFIXES)]

    patches: list[Patch] = []
    seen: set[Path] = set()
    taxa_counts: dict[str, Counter] = {r: Counter() for r in TAXON_RANKS}

    for jp in json_paths:
        try:
            data = json.loads(jp.read_text())
        except Exception:
            continue
        folder = jp.parent
        for shape in data.get("shapes", []):
            rel = shape.get("patch_path", "") or ""
            if not rel:
                continue
            jpg = folder / Path(rel).name          # patch lives beside the JSON
            if not jpg.is_file() or jpg in seen:
                continue
            seen.add(jpg)

            taxa = {r: shape.get(r) for r in TAXON_RANKS}
            for r in TAXON_RANKS:
                if taxa[r]:
                    taxa_counts[r][taxa[r]] += 1

            cluster = shape.get("clusterID")
            conf = shape.get("confidence_ID")
            if conf is None:
                conf = shape.get("score", shape.get("confidence_detection", 0.0))

            patches.append(Patch(
                jpg_path=jpg,
                nobg_path=_nobg_for(jpg),
                label=shape.get("label", "") or "",
                cluster=float(cluster) if cluster is not None else None,
                confidence=float(conf) if conf is not None else 0.0,
                taxa=taxa,
            ))

    source = "mothbox"
    if not patches:
        # Plain-folder fallback: every image becomes a metadata-less patch.
        source = "plain-folder"
        all_imgs = [p for p in sorted(root.rglob("*"))
                    if p.suffix.lower() in IMAGE_EXTS and "visualizations" not in p.parts]
        base_stems: set[str] = set()
        for p in all_imgs:
            if not p.name.endswith(NOBG_SUFFIX):
                patches.append(Patch(jpg_path=p, nobg_path=_nobg_for(p)))
                base_stems.add(p.stem)
        # Orphan _nobg.png files (no base image beside them) — e.g. a folder that
        # holds only pre-extracted silhouettes — become patches in their own right.
        for p in all_imgs:
            if p.name.endswith(NOBG_SUFFIX) and p.name[:-len(NOBG_SUFFIX)] not in base_stems:
                patches.append(Patch(jpg_path=p, nobg_path=p))

    n_nobg = sum(1 for p in patches if p.has_nobg)
    clusters = {p.cluster_int for p in patches if p.cluster_int is not None}
    n_noise = sum(1 for p in patches if p.cluster is not None and p.is_noise)

    return ScanResult(
        patches=patches,
        n_jsons=len(json_paths),
        n_nobg=n_nobg,
        n_clusters=len(clusters),
        n_noise=n_noise,
        taxa_counts=taxa_counts,
        source=source,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Ordering / selection
# ══════════════════════════════════════════════════════════════════════════════

def pick_representatives(patches: list[Patch]) -> list[Patch]:
    """
    Keep one patch per integer cluster (the highest-confidence member — fast,
    needs no image decoding). Noise/unclustered patches (cluster < 0 or missing)
    are each kept as their own singleton.
    """
    best: dict[int, Patch] = {}
    singletons: list[Patch] = []
    for p in patches:
        ci = p.cluster_int
        if ci is None:
            singletons.append(p)
        elif ci not in best or p.confidence > best[ci].confidence:
            best[ci] = p
    return list(best.values()) + singletons


def filter_quality(
    patches: list[Patch],
    prefer_nobg: bool,
    *,
    blur_drop_pct: float = 0.0,      # drop the blurriest N% (0 = keep all)
    opacity_drop_pct: float = 0.0,   # drop the least-opaque N% (0 = keep all)
    progress_cb=None,
) -> list[Patch]:
    """Drop out-of-focus smudges and near-empty patches. Both cutoffs are
    percentiles of the current set, so they adapt to any dataset. Scores are
    decoded once and cached on each Patch, so re-running with a different
    percentage is instant."""
    if blur_drop_pct <= 0 and opacity_drop_pct <= 0:
        return patches

    todo = [p for p in patches if p._focus is None or p._q_key != prefer_nobg]
    done = 0
    with ThreadPoolExecutor(max_workers=_workers()) as ex:      # decode is GIL-free
        for _ in ex.map(lambda p: p.compute_quality(prefer_nobg), todo):
            done += 1
            if progress_cb and (done % 50 == 0 or done == len(todo)):
                progress_cb(done / max(1, len(todo)),
                            f"scoring quality {done:,}/{len(todo):,}")

    keep = patches
    if blur_drop_pct > 0 and keep:
        thr = np.percentile([p._focus for p in keep], blur_drop_pct)
        keep = [p for p in keep if p._focus >= thr]
    if opacity_drop_pct > 0 and keep:
        thr = np.percentile([p._opaque for p in keep], opacity_drop_pct)
        keep = [p for p in keep if p._opaque >= thr]
    return keep


def order_patches(
    patches: list[Patch],
    *,
    sort_mode: str = "none",        # none | size | cluster | taxon
    taxon_rank: str = "order",
    representative: bool = False,
    exclude_noise: bool = False,
    large_first: bool = True,
    seed: int = 42,
) -> list[Patch]:
    """Apply representative-reduction, noise filtering, and sorting."""
    rng = random.Random(seed)
    out = list(patches)

    if exclude_noise:
        out = [p for p in out if not p.is_noise]

    if representative:
        out = pick_representatives(out)

    if sort_mode == "size":
        out.sort(key=lambda p: p.size(), reverse=large_first)
    elif sort_mode == "cluster":
        # Contiguous clusters (ascending), noise last; within a cluster keep seq order.
        out.sort(key=lambda p: (p.is_noise,
                                p.cluster_int if p.cluster_int is not None else 0,
                                p.cluster if p.cluster is not None else 0.0))
    elif sort_mode == "taxon":
        upto = TAXON_RANKS.index(taxon_rank) + 1
        ranks = TAXON_RANKS[:upto]
        # Missing names sort last; group identical taxa together.
        out.sort(key=lambda p: tuple((p.taxon(r) is None, p.taxon(r) or "") for r in ranks))
    else:
        rng.shuffle(out)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# Image / mask / compositing helpers  (shared by every layout)
# ══════════════════════════════════════════════════════════════════════════════

def load_image(path: Path, scale: float) -> Image.Image | None:
    try:
        img = Image.open(path).convert("RGBA")
        if scale != 1.0:
            w, h = img.size
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        return img
    except Exception as e:
        print(f"  ⚠  Could not load {path.name}: {e}")
        return None


def get_tight_bbox(img: Image.Image) -> tuple[int, int, int, int] | None:
    alpha = np.array(img.split()[3])
    rows  = np.any(alpha > ALPHA_THRESHOLD, axis=1)
    cols  = np.any(alpha > ALPHA_THRESHOLD, axis=0)
    if not rows.any():
        return None
    r0, r1 = int(np.argmax(rows)), int(len(rows) - 1 - np.argmax(rows[::-1]))
    c0, c1 = int(np.argmax(cols)), int(len(cols) - 1 - np.argmax(cols[::-1]))
    return r0, c0, r1 + 1, c1 + 1


def get_mask(img: Image.Image, padding: int) -> tuple[np.ndarray, int, int]:
    """
    Tight silhouette mask (cropped to non-transparent bbox, dilated by padding).
    Returns (mask, row_offset, col_offset) — offsets locate the mask's top-left
    within the full image so the image can be composited at the right spot.
    """
    bbox = get_tight_bbox(img)
    if bbox is None:
        return np.zeros((1, 1), dtype=bool), 0, 0
    r0, c0, r1, c1 = bbox
    margin = padding + 1
    r0c, c0c = max(0, r0 - margin), max(0, c0 - margin)
    r1c, c1c = min(img.height, r1 + margin), min(img.width, c1 + margin)

    alpha = np.array(img.split()[3])[r0c:r1c, c0c:c1c]
    mask  = alpha > ALPHA_THRESHOLD
    if padding > 0:
        struct = np.ones((padding * 2 + 1, padding * 2 + 1), dtype=bool)
        mask   = binary_dilation(mask, structure=struct)
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if rows.any():
            tr0 = int(np.argmax(rows)); tr1 = int(len(rows) - 1 - np.argmax(rows[::-1])) + 1
            tc0 = int(np.argmax(cols)); tc1 = int(len(cols) - 1 - np.argmax(cols[::-1])) + 1
            mask = mask[tr0:tr1, tc0:tc1]
            r0c += tr0; c0c += tc0
    return mask, r0c, c0c


def place_image(canvas: np.ndarray, img: Image.Image, row: int, col: int,
                off_r: int = 0, off_c: int = 0) -> None:
    """Alpha-composite img onto canvas; mask top-left sits at (row,col) and is
    off_r/off_c pixels into the image, so the image is drawn at (row-off_r, …)."""
    H, W = canvas.shape[:2]
    ih, iw = img.height, img.width
    dr, dc = row - off_r, col - off_c
    r0, c0 = max(0, dr), max(0, dc)
    r1, c1 = min(H, dr + ih), min(W, dc + iw)
    if r1 <= r0 or c1 <= c0:
        return
    mr0, mc0 = r0 - dr, c0 - dc
    mr1, mc1 = r1 - dr, c1 - dc
    src = np.array(img)[mr0:mr1, mc0:mc1].astype(float)
    dst = canvas[r0:r1, c0:c1].astype(float)
    sa = src[..., 3:4] / 255.0
    da = dst[..., 3:4] / 255.0
    oa = sa + da * (1 - sa)
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = np.where(oa > 0, (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / oa, 0)
    res = np.zeros_like(dst)
    res[..., :3] = np.clip(rgb, 0, 255)
    res[..., 3]  = np.clip(oa[..., 0] * 255, 0, 255)
    canvas[r0:r1, c0:c1] = res.astype(np.uint8)


def draw_outline(canvas: np.ndarray, mask: np.ndarray, row: int, col: int,
                 thickness: int, color: tuple) -> None:
    struct = np.ones((thickness * 2 + 1, thickness * 2 + 1), dtype=bool)
    om = binary_dilation(mask, structure=struct)
    H, W = canvas.shape[:2]
    ih, iw = om.shape
    r0, c0 = max(0, row), max(0, col)
    r1, c1 = min(H, row + ih), min(W, col + iw)
    if r1 <= r0 or c1 <= c0:
        return
    region = om[r0 - row:r1 - row, c0 - col:c1 - col]
    dst = canvas[r0:r1, c0:c1]
    paint = region & (dst[..., 3] == 0)
    dst[paint] = [*color, 255]
    canvas[r0:r1, c0:c1] = dst


def parse_bg(bg) -> tuple | None:
    """Resolve a background spec to an (r,g,b) tuple, or None for transparent.
    Accepts: None / 'transparent' / 'white' / 'black' / 'r,g,b' / (r,g,b) /
    '#rrggbb' / '#rgb' / 'rgb(r,g,b)' / 'rgba(r,g,b,a)' (as from a colour picker)."""
    if bg is None:
        return None
    if isinstance(bg, (tuple, list)):
        return tuple(int(x) for x in bg[:3])
    s = str(bg).strip().lower()
    if s in ("", "none", "transparent", "custom color"):
        return None
    if s == "white":
        return (255, 255, 255)
    if s == "black":
        return (0, 0, 0)
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) >= 6:
            try:
                return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
            except ValueError:
                return None
    if s.startswith("rgb"):
        nums = s[s.find("(") + 1:s.find(")")].split(",")
        try:
            return tuple(int(round(float(x))) for x in nums[:3])
        except ValueError:
            return None
    try:
        return tuple(int(x) for x in s.split(","))
    except Exception:
        return None


def _fill_bg(canvas: np.ndarray, bg: tuple | None) -> None:
    if bg is not None:
        canvas[:, :, :3] = bg
        canvas[:, :, 3] = 255


# ══════════════════════════════════════════════════════════════════════════════
# Layout 1 — BAR  (fills bottom-up; canvas width fixed, height grows)
# ══════════════════════════════════════════════════════════════════════════════

class BarPacker:
    """Shelf packer: left-to-right rows, bottom-to-top, canvas grows upward."""
    EXPAND_CHUNK = 5000

    def __init__(self, width: int, initial_height: int, bg: tuple | None):
        self.W, self.bg = width, bg
        self.H = initial_height
        self.canvas = np.zeros((initial_height, width, 4), dtype=np.uint8)
        self.occ    = np.zeros((initial_height, width), dtype=bool)
        _fill_bg(self.canvas, bg)
        self.shelf_top = initial_height
        self.shelf_x = 0
        self.shelf_h = 0
        self.highest_used = initial_height

    def _expand(self):
        ec = np.zeros((self.EXPAND_CHUNK, self.W, 4), dtype=np.uint8)
        eo = np.zeros((self.EXPAND_CHUNK, self.W), dtype=bool)
        _fill_bg(ec, self.bg)
        self.canvas = np.concatenate([ec, self.canvas], axis=0)
        self.occ    = np.concatenate([eo, self.occ], axis=0)
        self.H += self.EXPAND_CHUNK
        self.shelf_top += self.EXPAND_CHUNK
        self.highest_used += self.EXPAND_CHUNK

    def _scan_row(self, row: int, mask: np.ndarray) -> int | None:
        iw = mask.shape[1]
        x = self.shelf_x
        while x + iw <= self.W:
            if not self._overlap(mask, row, x):
                return x
            x += 1
        return None

    def _overlap(self, mask: np.ndarray, row: int, col: int) -> bool:
        ih, iw = mask.shape
        return bool(np.any(self.occ[row:row + ih, col:col + iw] & mask))

    def add(self, img, mask, off_r, off_c, outline, outline_px, rng) -> bool:
        ih, iw = mask.shape
        if iw > self.W:
            return False
        row = self.shelf_top - ih
        if row < 0:
            self._expand(); row = self.shelf_top - ih
        x = self._scan_row(row, mask)
        if x is None:
            self.shelf_top -= max(self.shelf_h, 1)
            self.shelf_x = 0; self.shelf_h = 0
            row = self.shelf_top - ih
            if row < 0:
                self._expand(); row = self.shelf_top - ih
            x = self._scan_row(row, mask)
            if x is None:
                return False
        self.occ[row:row + ih, x:x + iw] |= mask
        if outline:
            color = (rng.randint(30, 255), rng.randint(30, 255), rng.randint(30, 255))
            draw_outline(self.canvas, mask, row, x, outline_px, color)
        place_image(self.canvas, img, row, x, off_r, off_c)
        self.shelf_x = x + iw
        self.shelf_h = max(self.shelf_h, ih)
        self.highest_used = min(self.highest_used, row)
        return True

    def result(self) -> np.ndarray:
        out = self.canvas[self.highest_used:, :]
        if self.bg is not None:
            blank = out[..., 3] == 0
            out[blank, :3] = self.bg
            out[blank, 3] = 255
        return out


def pack_bar(items, width, scale, padding, bg, outline, outline_px, prefer_nobg,
             seed, progress_cb=None) -> tuple[np.ndarray, dict]:
    rng = random.Random(seed)
    # Estimate an initial height from a sample so the canvas rarely has to grow.
    sample = items[:min(50, len(items))]
    hs, ws = [], []
    for p in sample:
        try:
            with Image.open(p.render_path(prefer_nobg)) as im:
                w, h = im.size
            hs.append(int(h * scale)); ws.append(int(w * scale))
        except Exception:
            pass
    if hs:
        avg_h, avg_w = int(np.mean(hs)), max(1, int(np.mean(ws)))
        per_row = max(1, width // avg_w)
        init_h = max(4000, avg_h * (len(items) // per_row + 1) * 2)
    else:
        init_h = 20000
    packer = BarPacker(width, init_h, bg)
    stats = _run_pack(items, scale, padding, prefer_nobg, outline, outline_px, rng,
                      lambda img, m, off_r, off_c: packer.add(img, m, off_r, off_c, outline, outline_px, rng),
                      progress_cb, "bar")
    return packer.result(), stats


# ══════════════════════════════════════════════════════════════════════════════
# Layout 2 & 3 — RADIAL spiral / SHAPE-packed  (fixed canvas, optional base mask)
# ══════════════════════════════════════════════════════════════════════════════

def _spiral_points(cx, cy, max_r, step) -> np.ndarray:
    """A center-outward Archimedean spiral of integer (row, col) grid points,
    spaced ~`step` px apart along and between arms. Deduplicated. Used as a
    precomputed candidate list so packing fills the whole canvas, not just a
    central clump."""
    pts, seen = [], set()
    r, theta = 0.0, 0.0
    while r <= max_r:
        y = int(round(cy + r * math.sin(theta)))
        x = int(round(cx + r * math.cos(theta)))
        key = (y, x)
        if key not in seen:
            seen.add(key)
            pts.append(key)
        theta += step / max(r, step)      # bounded angular step near the centre
        r = step * theta / (2 * math.pi)
    return np.array(pts, dtype=np.int32) if pts else np.zeros((0, 2), np.int32)


def _median_min_dim(items, prefer_nobg, scale, seed=42) -> int:
    """Estimate the typical scaled insect min-dimension from a *random* sample of
    headers. Sampling randomly (not the head) matters because the list is often
    size-sorted, so the first items are the largest and would bias the estimate."""
    rng = random.Random(seed)
    sample = items if len(items) <= 80 else rng.sample(items, 80)
    dims = []
    for p in sample:
        try:
            with Image.open(p.render_path(prefer_nobg)) as im:
                w, h = im.size
            dims.append(min(w, h) * scale)
        except Exception:
            pass
    return int(np.median(dims)) if dims else 40


def load_base_mask(path: str | Path, width: int) -> tuple[np.ndarray, int, int]:
    """
    Rasterize a base silhouette image to a boolean fill mask, resized so its
    width == `width`. Transparent PNG → opaque area is fill; otherwise dark
    pixels are fill. Returns (mask_bool, W, H).
    """
    img = Image.open(path)
    if "A" in img.getbands():
        arr = np.array(img.convert("RGBA"))
        fill = arr[..., 3] > 0
    else:
        arr = np.array(img.convert("L"))
        fill = arr < 128
    fimg = Image.fromarray(fill.astype(np.uint8) * 255)
    h = max(1, int(fimg.height * (width / fimg.width)))
    fimg = fimg.resize((width, h), Image.NEAREST)
    mask = np.array(fimg) > 127
    return mask, width, h


def pack_canvas(items, width, height, scale, padding, bg, outline, outline_px,
                prefer_nobg, seed, base_mask=None,
                progress_cb=None, layout="radial") -> tuple[np.ndarray, dict]:
    """Dense center-outward packing on a fixed canvas. If base_mask is given,
    insects are only placed where they fit fully inside the silhouette
    (shape-packing).

    A spiral of candidate positions is precomputed once; a moving cursor with a
    backtrack window scans it, so the canvas fills from the centre outward while
    smaller insects still slot into gaps left by larger ones."""
    rng = random.Random(seed)
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    occ    = np.zeros((height, width), dtype=bool)
    _fill_bg(canvas, bg)

    if base_mask is not None:
        ys, xs = np.where(base_mask)
        cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (height // 2, width // 2)
    else:
        cy, cx = height // 2, width // 2

    # Candidate spiral: step ~ half the typical insect so packing is tight but
    # the list stays bounded. Clamp so we never build a pathologically huge list.
    med = _median_min_dim(items, prefer_nobg, scale)
    step = max(3, med // 2)
    max_r = math.hypot(width, height)
    while math.pi * (max_r / step) ** 2 > _CAND_CAP:    # cap candidate count
        step += 1
    cand = _spiral_points(cx, cy, max_r, step)
    if len(cand):     # keep only in-bounds candidates so occ[sy, sx] is always safe
        inb = ((cand[:, 0] >= 0) & (cand[:, 0] < height)
               & (cand[:, 1] >= 0) & (cand[:, 1] < width))
        cand = cand[inb]
    if base_mask is not None and len(cand):
        cand = cand[base_mask[cand[:, 0], cand[:, 1]]]
    cand_y = cand[:, 0].astype(int).tolist()    # plain lists → fast Python-loop access
    cand_x = cand[:, 1].astype(int).tolist()
    n_cand = len(cand_y)
    window = _CAND_WINDOW              # how far the cursor may backtrack for gaps
    max_probe = _CAND_MAX_PROBE        # bound per-insect search so a full canvas
                                       # rejects quickly instead of rescanning all

    state = {"cursor": 0}
    # Once a candidate's centre pixel is covered it can never host another insect
    # (occupancy only grows), so mark it permanently dead and skip it in O(1)
    # thereafter — this keeps even a fine candidate grid fast on a full canvas.
    dead = bytearray(n_cand)

    def can_place(mask, row, col) -> bool:
        ih, iw = mask.shape
        if row < 0 or col < 0 or row + ih > height or col + iw > width:
            return False
        if np.any(occ[row:row + ih, col:col + iw] & mask):
            return False
        if base_mask is not None and np.any(mask & ~base_mask[row:row + ih, col:col + iw]):
            return False
        return True

    def try_place(img, mask, off_r, off_c) -> bool:
        ih, iw = mask.shape
        ro, co = ih // 2, iw // 2
        start = state["cursor"]
        # Scan forward from the cursor, then wrap around to the gaps behind it, so
        # an insect that doesn't fit ahead still fills a hole further in. Dead
        # candidates (centre already covered) are skipped inline in O(1) with no
        # function call; max_probe bounds only the *expensive* footprint checks,
        # so a full canvas is rejected quickly without rescanning everything.
        probes = 0
        for i in chain(range(start, n_cand), range(0, start)):
            if dead[i]:
                continue
            sy, sx = cand_y[i], cand_x[i]
            if occ[sy, sx]:            # centre covered → retire this candidate
                dead[i] = 1
                continue
            row, col = sy - ro, sx - co
            if can_place(mask, row, col):
                occ[row:row + ih, col:col + iw] |= mask
                if outline:
                    color = (rng.randint(30, 255), rng.randint(30, 255), rng.randint(30, 255))
                    draw_outline(canvas, mask, row, col, outline_px, color)
                place_image(canvas, img, row, col, off_r, off_c)
                state["cursor"] = max(0, i - window)   # bias next insect to backfill
                return True
            probes += 1
            if probes >= max_probe:
                return False
        return False

    stats = _run_pack(items, scale, padding, prefer_nobg, outline, outline_px, rng,
                      lambda img, m, off_r, off_c: try_place(img, m, off_r, off_c),
                      progress_cb, layout)
    stats["candidates"] = n_cand
    return canvas, stats


# ── Shared packing loop (loads, masks, calls a placement fn) ──────────────────

def _workers() -> int:
    """Threads for image decoding. PIL releases the GIL while decoding, so this
    scales well; cap at 8 to leave the machine responsive."""
    return min(8, (os.cpu_count() or 4))


def _run_pack(items, scale, padding, prefer_nobg, outline, outline_px, rng,
              place_fn, progress_cb, layout) -> dict:
    placed = invalid = no_fit = nobg_used = skipped = 0
    total = len(items)
    # Fixed-size canvases (radial/shape) can genuinely fill up. Once we've had a
    # long run of consecutive placement failures, the canvas is effectively full,
    # so stop instead of grinding through the rest. Bar mode grows, so it never
    # trips this.
    consec_fail = 0
    stop_after = max(100, total // 12) if layout != "bar" else total + 1
    t0 = time.time()

    # Decoding (esp. multi-megapixel patches) dominates, so load+mask images in a
    # thread pool a batch ahead while placement stays single-threaded and in order
    # (it mutates the shared canvas). Batching bounds how many decoded images are
    # held in memory at once.
    def load_one(patch):
        img = load_image(patch.render_path(prefer_nobg), scale)
        if img is None:
            return patch, None, None, 0, 0
        mask, off_r, off_c = get_mask(img, padding)
        return patch, img, mask, off_r, off_c

    BATCH = 128
    idx = 0
    stop = False
    with ThreadPoolExecutor(max_workers=_workers()) as ex:
        for bstart in range(0, total, BATCH):
            for patch, img, mask, off_r, off_c in ex.map(load_one, items[bstart:bstart + BATCH]):
                if prefer_nobg and patch.has_nobg:
                    nobg_used += 1
                if img is None or not mask.any():
                    invalid += 1
                elif place_fn(img, mask, off_r, off_c):
                    placed += 1
                    consec_fail = 0
                else:
                    no_fit += 1
                    consec_fail += 1
                idx += 1
                if progress_cb and (idx % 25 == 0 or idx == total):
                    progress_cb(idx / total,
                                f"{layout}: {idx:,}/{total:,}  placed={placed:,}")
                if consec_fail >= stop_after:
                    skipped = total - idx      # canvas full — don't try the rest
                    stop = True
                    break
            if stop:
                break
    return {
        "placed": placed, "invalid": invalid, "no_fit": no_fit,
        "nobg_used": nobg_used, "skipped": skipped, "seconds": time.time() - t0,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Top-level render
# ══════════════════════════════════════════════════════════════════════════════

def render(
    patches: list[Patch],
    *,
    layout: str = "bar",
    # selection / order
    sort_mode: str = "size",
    taxon_rank: str = "order",
    representative: bool = False,
    exclude_noise: bool = False,
    large_first: bool = True,
    prefer_nobg: bool = True,
    require_nobg: bool = False,
    blur_drop_pct: float = 0.0,
    opacity_drop_pct: float = 0.0,
    limit: int = 0,
    # geometry / style
    width: int = 2000,
    scale: float = 0.2,
    padding: int = 2,
    background: str = "transparent",
    outline: bool = False,
    base_mask_path: str | None = None,
    seed: int = 42,
    progress_cb=None,
) -> tuple[np.ndarray, dict, list[Patch]]:
    """Order the patches and pack them into the chosen layout. Returns
    (rgba_array, stats, ordered_patches_used)."""
    if require_nobg:
        patches = [p for p in patches if p.has_nobg]

    ordered = order_patches(
        patches, sort_mode=sort_mode, taxon_rank=taxon_rank,
        representative=representative, exclude_noise=exclude_noise,
        large_first=large_first, seed=seed,
    )
    if limit and limit > 0:
        ordered = ordered[:limit]

    # Quality filter runs on the (already limited) render set, so it only ever
    # decodes the images actually being drawn — not the whole dataset.
    n_pre = len(ordered)
    ordered = filter_quality(ordered, prefer_nobg,
                             blur_drop_pct=blur_drop_pct,
                             opacity_drop_pct=opacity_drop_pct,
                             progress_cb=progress_cb)
    n_filtered = n_pre - len(ordered)
    if not ordered:
        raise ValueError("No patches to render after filtering. Loosen the options.")

    bg = parse_bg(background)
    outline_px = max(1, padding)

    if layout == "bar":
        canvas, stats = pack_bar(ordered, width, scale, padding, bg, outline,
                                 outline_px, prefer_nobg, seed, progress_cb)
    elif layout == "radial":
        # Radial is always square, sized by width.
        canvas, stats = pack_canvas(ordered, width, width, scale, padding, bg,
                                    outline, outline_px, prefer_nobg, seed,
                                    base_mask=None,
                                    progress_cb=progress_cb, layout="radial")
    elif layout == "shape":
        if not base_mask_path:
            raise ValueError("Shape layout needs a base mask image.")
        mask, W, H = load_base_mask(base_mask_path, width)
        canvas, stats = pack_canvas(ordered, W, H, scale, padding, bg, outline,
                                    outline_px, prefer_nobg, seed, base_mask=mask,
                                    progress_cb=progress_cb,
                                    layout="shape")
    else:
        raise ValueError(f"Unknown layout: {layout}")

    stats["count"] = len(ordered)
    stats["filtered_out"] = n_filtered
    return canvas, stats, ordered


def default_output_path(root: str | Path, layout: str, stats: dict) -> Path:
    vis = Path(root).expanduser() / "visualizations"
    vis.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return vis / f"mothviz_{layout}_{stats.get('count', 0)}_{stamp}.png"


# ══════════════════════════════════════════════════════════════════════════════
# Gradio UI
# ══════════════════════════════════════════════════════════════════════════════

def pick_folder(current_path: str = "") -> str:
    """Open a native folder-picker dialog and return the chosen path ("" if the
    user cancels). Uses the macOS `osascript` picker, falling back to a tkinter
    dialog elsewhere. Only works where the app runs locally with a display."""
    initial = current_path if os.path.isdir(current_path) else os.path.dirname(current_path or "")

    if sys.platform == "darwin":
        loc = ""
        if initial and os.path.isdir(initial):
            esc = initial.replace("\\", "\\\\").replace('"', '\\"')
            loc = f' default location (POSIX file "{esc}")'
        script = f'POSIX path of (choose folder with prompt "Select dataset folder"{loc})'
        try:
            r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
            if r.returncode == 0:
                return (r.stdout or "").strip()
            return ""          # non-zero → user cancelled (or picker failed)
        except Exception:
            pass               # fall through to tkinter

    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        chosen = filedialog.askdirectory(initialdir=initial or None)
        root.destroy()
        return chosen or ""
    except Exception:
        return ""


def build_ui(initial_input: str = "") -> "gr.Blocks":
    if gr is None:
        raise RuntimeError("gradio is not installed. `pip install gradio` to use the UI.")

    with gr.Blocks(title="MothViz — Mothbox patch mosaics", theme=gr.themes.Soft()) as demo:
        scan_state = gr.State(None)   # holds ScanResult
        root_state = gr.State("")

        gr.Markdown("# 🦋 MothViz — Mothbox patch mosaics\n"
                    "Pack Mothbox insect patches into a **bar**, **radial** spiral, "
                    "or **shape** silhouette. Reads clusters & taxonomy straight from "
                    "the `*_botdetection.json` files.")

        with gr.Row():
            input_box = gr.Textbox(
                label="Dataset folder",
                value=initial_input,
                placeholder="Browse… or paste a path (a dataset, its _processed folder, or a single night)",
                scale=4,
            )
            browse_btn = gr.Button("📁 Browse…", variant="secondary", scale=1, min_width=120)
            scan_btn = gr.Button("🔍 Scan", variant="primary", scale=1, min_width=100)
        scan_md = gr.Markdown("")

        with gr.Row():
            # ── Selection & ordering ──
            with gr.Column():
                gr.Markdown("### Selection & order")
                sort_mode = gr.Radio(
                    ["none", "size", "cluster", "taxon"], value="size",
                    label="Sort by",
                    info="cluster & taxon come from the Mothbox JSON metadata",
                )
                taxon_rank = gr.Dropdown(
                    UI_TAXON_RANKS, value="order", label="Taxon rank (for taxon sort)",
                )
                representative = gr.Checkbox(
                    False, label="One representative image per cluster",
                    info="De-duplicate: keep the highest-confidence patch per cluster",
                )
                exclude_noise = gr.Checkbox(
                    False, label="Exclude unclustered / noise (clusterID = -1)",
                )
                large_first = gr.Checkbox(
                    True, label="Largest first (bottom of bar / centre of spiral)",
                )
                limit = gr.Number(
                    2000, label="Limit (0 = all)", precision=0,
                    info="Big nights can hold 50k+ patches — cap for a quick preview",
                )

            # ── Images ──
            with gr.Column():
                gr.Markdown("### Patch images")
                nobg_mode = gr.Radio(
                    ["Prefer transparent (fall back to jpg)",
                     "Only transparent (nobg)",
                     "Original jpg"],
                    value="Prefer transparent (fall back to jpg)",
                    label="Patch image source",
                    info="Transparent _nobg.png silhouettes interlock cleanly; "
                         "jpgs pack as opaque rectangles",
                )
                scale = gr.Slider(0.05, 1.0, value=0.2, step=0.05, label="Scale")
                padding = gr.Slider(0, 12, value=2, step=1, label="Padding (px gap)")
                outline = gr.Checkbox(False, label="Draw coloured silhouette outline")
                gr.Markdown("**Quality filter** — 0 = keep everything")
                blur_drop = gr.Slider(
                    0, 60, value=0, step=5, label="Drop blurriest %",
                    info="Removes out-of-focus smudges. Scores all images the "
                         "first time, then re-renders are instant.",
                )
                opacity_drop = gr.Slider(
                    0, 60, value=0, step=5, label="Drop least-opaque %",
                    info="Removes near-empty patches (only a few solid pixels)",
                )

            # ── Layout & canvas ──
            with gr.Column():
                gr.Markdown("### Layout & canvas")
                layout = gr.Radio(
                    ["bar", "radial", "shape"], value="bar", label="Layout",
                    info="bar auto-heights · radial is square (uses Width) · "
                         "shape uses the mask's aspect",
                )
                width = gr.Number(2000, label="Width (px)", precision=0)
                background = gr.Radio(
                    ["transparent", "black", "white", "custom color"],
                    value="transparent", label="Background",
                )
                bg_color = gr.ColorPicker(
                    value="#3050a0", label="Custom background colour", visible=False,
                )
                base_mask = gr.Image(
                    label="Base mask (shape layout): opaque/dark = fill",
                    type="filepath", height=140,
                )
                seed = gr.Number(42, label="Seed", precision=0)

        with gr.Row():
            render_btn = gr.Button("🎨 Render mosaic", variant="primary", scale=2)
        result_md = gr.Markdown("")
        preview = gr.Image(label="Preview (full-resolution PNG saved to disk)",
                           type="filepath")
        out_file = gr.File(label="Saved PNG")

        # ── Callbacks ──
        def do_scan(folder):
            if not folder or not Path(folder).expanduser().exists():
                return None, folder, "⚠️ Folder not found."
            res = scan_dataset(folder)
            return res, folder, res.summary()

        scan_btn.click(do_scan, [input_box], [scan_state, root_state, scan_md])

        background.change(lambda m: gr.update(visible=(m == "custom color")),
                          background, bg_color)

        # Map the friendly source choice to the two internal flags.
        NOBG_MODES = {
            "Prefer transparent (fall back to jpg)": (True, False),
            "Only transparent (nobg)":               (True, True),
            "Original jpg":                          (False, False),
        }

        def do_browse(current):
            # Native folder picker; keep the current path if the user cancels.
            chosen = pick_folder(current) or current
            if not chosen or not Path(chosen).expanduser().exists():
                return chosen, None, chosen, ("⚠️ Folder not found." if chosen else "")
            res = scan_dataset(chosen)
            return chosen, res, chosen, res.summary()   # pick + scan in one step

        browse_btn.click(do_browse, [input_box],
                         [input_box, scan_state, root_state, scan_md])

        def do_render(res, root, layout, sort_mode, taxon_rank, representative,
                      exclude_noise, large_first, limit, nobg_mode, blur_drop,
                      opacity_drop, scale, padding, outline, width, background,
                      bg_color, base_mask, seed, progress=gr.Progress()):
            if res is None:
                res = scan_dataset(root)
                if not res.patches:
                    return "⚠️ Scan a valid dataset folder first.", None, None
            prefer_nobg, require_nobg = NOBG_MODES.get(nobg_mode, (True, False))
            bg = bg_color if background == "custom color" else background
            try:
                canvas, stats, _ = render(
                    res.patches,
                    layout=layout, sort_mode=sort_mode, taxon_rank=taxon_rank,
                    representative=representative, exclude_noise=exclude_noise,
                    large_first=large_first, prefer_nobg=prefer_nobg,
                    require_nobg=require_nobg, blur_drop_pct=float(blur_drop),
                    opacity_drop_pct=float(opacity_drop), limit=int(limit or 0),
                    width=int(width), scale=float(scale),
                    padding=int(padding), background=bg, outline=outline,
                    base_mask_path=base_mask, seed=int(seed),
                    progress_cb=lambda f, d: progress(f, desc=d),
                )
            except Exception as e:
                return f"❌ {e}", None, None

            out_path = default_output_path(root, layout, stats)
            Image.fromarray(canvas).save(out_path, "PNG")

            H, W = canvas.shape[:2]
            # A bar can be 2000×40000px — downscale a copy for the browser preview,
            # but keep the full-resolution PNG as the download.
            preview_path = str(out_path)
            if max(H, W) > 1800:
                thumb = Image.fromarray(canvas)
                thumb.thumbnail((1800, 1800), Image.LANCZOS)
                preview_path = str(out_path.with_name(out_path.stem + "_preview.png"))
                thumb.save(preview_path, "PNG")

            filt = (f" · quality-filtered={stats['filtered_out']:,}"
                    if stats.get("filtered_out") else "")
            full = ("  \n⚠️ Canvas filled up — raise Width/Height, lower Scale, or "
                    "lower the Limit to place more." if stats.get("skipped") else "")
            msg = (f"✅ **{stats['count']:,}** patches → **{W:,}×{H:,}px**  \n"
                   f"placed={stats['placed']:,} · couldn't-fit={stats['no_fit']:,} · "
                   f"invalid={stats['invalid']:,} · nobg used={stats['nobg_used']:,}{filt}{full}  \n"
                   f"⏱ {stats['seconds']:.1f}s → `{out_path}`")
            return msg, preview_path, str(out_path)

        render_btn.click(
            do_render,
            [scan_state, root_state, layout, sort_mode, taxon_rank, representative,
             exclude_noise, large_first, limit, nobg_mode,
             blur_drop, opacity_drop, scale, padding, outline, width,
             background, bg_color, base_mask, seed],
            [result_md, preview, out_file],
        )

    return demo


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="MothViz — Mothbox patch mosaic visualizer.")
    ap.add_argument("--input", "-i", default="", help="Dataset folder to prefill/scan.")
    ap.add_argument("--render", action="store_true",
                    help="Render headless instead of launching the UI.")
    ap.add_argument("--layout", default="bar", choices=["bar", "radial", "shape"])
    ap.add_argument("--sort", default="size", choices=["none", "size", "cluster", "taxon"])
    ap.add_argument("--taxon-rank", default="order", choices=UI_TAXON_RANKS)
    ap.add_argument("--representative", action="store_true")
    ap.add_argument("--exclude-noise", action="store_true")
    ap.add_argument("--no-nobg", action="store_true", help="Do not prefer _nobg.png.")
    ap.add_argument("--require-nobg", action="store_true")
    ap.add_argument("--blur-drop", type=float, default=0.0,
                    help="Drop the blurriest N%% of patches (out-of-focus smudges).")
    ap.add_argument("--opacity-drop", type=float, default=0.0,
                    help="Drop the least-opaque N%% of patches (near-empty).")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--width", type=int, default=2000,
                    help="Canvas width. Radial is square (width×width); bar/shape "
                         "derive height automatically.")
    ap.add_argument("--scale", type=float, default=0.2)
    ap.add_argument("--padding", type=int, default=2)
    ap.add_argument("--background", default="transparent")
    ap.add_argument("--outline", action="store_true")
    ap.add_argument("--base-mask", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--share", action="store_true", help="Gradio public share link.")
    args = ap.parse_args()

    if not args.render:
        demo = build_ui(initial_input=args.input)
        demo.launch(share=args.share, inbrowser=True)
        return

    if not args.input:
        ap.error("--render requires --input")
    print(f"Scanning {args.input} …")
    res = scan_dataset(args.input)
    print(res.summary().replace("**", "").replace("- ", "  "))
    if not res.patches:
        return

    def cli_progress(frac, desc):
        print(f"\r  {desc}   ({frac*100:5.1f}%)", end="")

    canvas, stats, _ = render(
        res.patches,
        layout=args.layout, sort_mode=args.sort, taxon_rank=args.taxon_rank,
        representative=args.representative, exclude_noise=args.exclude_noise,
        large_first=True, prefer_nobg=not args.no_nobg, require_nobg=args.require_nobg,
        blur_drop_pct=args.blur_drop, opacity_drop_pct=args.opacity_drop,
        limit=args.limit, width=args.width, scale=args.scale,
        padding=args.padding, background=args.background, outline=args.outline,
        base_mask_path=args.base_mask, seed=args.seed, progress_cb=cli_progress,
    )
    print()
    out_path = default_output_path(args.input, args.layout, stats)
    Image.fromarray(canvas).save(out_path, "PNG")
    H, W = canvas.shape[:2]
    print(f"✓ {stats['count']:,} patches → {W:,}×{H:,}px  "
          f"(placed={stats['placed']:,}, no_fit={stats['no_fit']:,}) in {stats['seconds']:.1f}s")
    print(f"✓ Saved → {out_path}")


if __name__ == "__main__":
    main()

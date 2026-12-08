"""Configurable paired CXR / lung-mask discovery, validation and leakage-safe splitting.

Supported layouts (auto-detected per split directory):
  A) <split>/<category>/cxr/*.png  +  <split>/<category>/masks/*.png     (disease sub-folders)
  B) <split>/cxr/*.png             +  <split>/masks/*.png                (no categories)
  C) <split>/*.png                 (flat; masks recognised by a stem suffix such as '_1', '_mask')
Images are NEVER all loaded into memory: this module only handles file paths until a pair is requested.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utils.image_utils import imread_gray, imread_mask
from utils.logging_utils import get_logger, progress

log = get_logger("dataset")


@dataclass
class Pair:
    image_id: str
    split: str
    category: str
    group_id: str
    cxr_path: str
    mask_path: str
    match_method: str


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def _images_in(d: Path) -> list[Path]:
    return sorted(p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in config.IMAGE_EXTS)


def _find_subdir(parent: Path, names) -> Path | None:
    wanted = {n.lower() for n in names}
    for p in sorted(Path(parent).iterdir()):
        if p.is_dir() and p.name.lower() in wanted:
            return p
    return None


def discover_pair_dirs(split_dir: Path):
    """Return a list of (category, cxr_dir, mask_dir, flat_flag)."""
    split_dir = Path(split_dir)
    cx, mk = _find_subdir(split_dir, config.CXR_DIR_NAMES), _find_subdir(split_dir, config.MASK_DIR_NAMES)
    if cx and mk:
        return [("all", cx, mk, False)]
    out = []
    for sub in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        cx, mk = _find_subdir(sub, config.CXR_DIR_NAMES), _find_subdir(sub, config.MASK_DIR_NAMES)
        if cx and mk:
            out.append((sub.name, cx, mk, False))
    if out:
        return out
    if _images_in(split_dir):
        return [("all", split_dir, split_dir, True)]
    return []


def _strip_token(stem: str):
    s = stem.lower()
    for t in config.MASK_FILENAME_TOKENS:
        if s.endswith(t.lower()):
            return s[: -len(t)]
    return None


def match_files(cxrs: list[Path], masks: list[Path]):
    """Match CXR files to masks. Returns (matches[(cxr, mask, method)], unmatched_cxr, orphan_masks, ambiguous)."""
    exact, token, digits = {}, {}, {}
    for m in masks:
        s = m.stem.lower()
        exact.setdefault(s, []).append(m)
        t = _strip_token(m.stem)
        if t:
            token.setdefault(t, []).append(m)
        d = re.findall(r"\d+", m.stem)
        if d:
            digits.setdefault(d[-1].lstrip("0") or "0", []).append(m)
    used, matches, unmatched, ambiguous = set(), [], [], []
    for c in cxrs:
        s = c.stem.lower()
        hit = None
        for method, table, key in (("exact", exact, s), ("suffix", token, s)):
            if key in table:
                cand = [m for m in table[key] if m not in used] or table[key]
                if len(cand) == 1:
                    hit = (cand[0], method)
                else:
                    ambiguous.append(c.name)
                break
        if hit is None and c.name not in ambiguous:
            d = re.findall(r"\d+", c.stem)
            if d:
                key = d[-1].lstrip("0") or "0"
                if key in digits and len(digits[key]) == 1:
                    hit = (digits[key][0], "trailing_number")
        if hit:
            used.add(hit[0])
            matches.append((c, hit[0], hit[1]))
        elif c.name not in ambiguous:
            unmatched.append(c)
    orphans = [m for m in masks if m not in used]
    return matches, unmatched, orphans, ambiguous


def group_id_for(stem: str) -> str:
    rx = config.PATIENT_ID_REGEX
    if rx:
        m = re.search(rx, stem)
        if m:
            return m.group(1)
    return stem


def scan_dataset(max_images: int | None = None):
    """Discover all pairs for the configured dataset. Returns (pairs, issues_df). Never reads pixel data."""
    pairs, issues = [], []
    for split, sdir in config.split_dirs().items():
        sdir = Path(sdir)
        if not sdir.is_dir():
            issues.append(dict(split=split, category="", item=str(sdir), severity="ERROR",
                               issue="split_directory_missing", detail="Check config.py paths."))
            continue
        found = discover_pair_dirs(sdir)
        if not found:
            issues.append(dict(split=split, category="", item=str(sdir), severity="ERROR",
                               issue="no_cxr_mask_folders_found", detail=f"contents: {[p.name for p in sdir.iterdir()][:10]}"))
        for cat, cdir, mdir, flat in found:
            if flat:
                allf = _images_in(cdir)
                masks = [p for p in allf if _strip_token(p.stem)]
                cxrs = [p for p in allf if p not in masks]
            else:
                cxrs, masks = _images_in(cdir), _images_in(mdir)
            matches, unmatched, orphans, ambiguous = match_files(cxrs, masks)
            for c in unmatched:
                issues.append(dict(split=split, category=cat, item=c.name, severity="ERROR", issue="missing_mask", detail=""))
            for c in ambiguous:
                issues.append(dict(split=split, category=cat, item=c, severity="ERROR", issue="ambiguous_mask_match", detail=""))
            for m in orphans:
                issues.append(dict(split=split, category=cat, item=m.name, severity="WARNING", issue="mask_without_cxr", detail=""))
            for c, m, method in matches:
                iid = _safe(c.stem) if cat == "all" else _safe(f"{cat}_{c.stem}")
                pairs.append(Pair(iid, split, cat, group_id_for(c.stem), str(c), str(m), method))
    # duplicate ids inside a split + the same id appearing in several splits (leakage warning)
    df = pd.DataFrame([asdict(p) for p in pairs])
    if not df.empty:
        dup = df[df.duplicated(["split", "image_id"], keep=False)]
        for _, r in dup.iterrows():
            issues.append(dict(split=r.split, category=r.category, item=r.image_id, severity="ERROR", issue="duplicate_image_id", detail=r.cxr_path))
        cross = df.groupby("image_id")["split"].nunique()
        for iid in cross[cross > 1].index:
            issues.append(dict(split="multiple", category="", item=iid, severity="WARNING", issue="same_id_in_multiple_splits",
                               detail="possible duplicated image across splits (leakage risk)"))
        pairs = [p for p in pairs if not ((df.image_id == p.image_id) & (df.split == p.split)).sum() > 1] if len(dup) else pairs
    if max_images:
        pairs = pairs[:max_images]
    return pairs, pd.DataFrame(issues, columns=["split", "category", "item", "severity", "issue", "detail"])


def validate_pairs(pairs: list[Pair]) -> pd.DataFrame:
    """Deep validation: readable files, identical dimensions, non-empty / binary masks."""
    rows = []
    for p in progress(pairs, "validating pairs"):
        row = dict(image_id=p.image_id, split=p.split, category=p.category, cxr=p.cxr_path, mask=p.mask_path,
                   match_method=p.match_method, status="ok", cxr_h=None, cxr_w=None, mask_h=None, mask_w=None,
                   mask_foreground_fraction=None, notes="")
        try:
            img = imread_gray(p.cxr_path)
            raw = imread_gray(p.mask_path)
            row.update(cxr_h=img.shape[0], cxr_w=img.shape[1], mask_h=raw.shape[0], mask_w=raw.shape[1])
            notes = []
            if img.shape != raw.shape:
                notes.append("dimension_mismatch" + ("(mask will be resized)" if config.ALLOW_MASK_RESIZE else ""))
                row["status"] = "warning" if config.ALLOW_MASK_RESIZE else "error"
            fg = float((raw > 127).mean())
            row["mask_foreground_fraction"] = round(fg, 4)
            if fg == 0:
                notes.append("empty_mask"); row["status"] = "error"
            nb = int(((raw != 0) & (raw != 255)).sum())
            if nb:
                notes.append(f"non_binary_mask_values({nb}px; thresholded at 127)")
            row["notes"] = "; ".join(notes)
        except Exception as e:  # unreadable file
            row.update(status="error", notes=f"unreadable: {e}")
        rows.append(row)
    return pd.DataFrame(rows)


def load_pair(p: Pair):
    """Return (gray uint8, lung mask bool) for one pair; the mask is resized to the CXR if needed."""
    img = imread_gray(p.cxr_path)
    mask, _ = imread_mask(p.mask_path, img.shape, allow_resize=config.ALLOW_MASK_RESIZE)
    return img, mask


def assign_group_splits(group_ids, ratios=None, seed=None) -> dict:
    """Deterministic split by GROUP (patient / original image) so variants never straddle splits."""
    ratios = ratios or config.CLASSIFIER_SPLIT_RATIOS
    seed = config.RANDOM_SEED if seed is None else seed
    groups = sorted(set(group_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    if n >= 3:
        n_val = max(1, n_val)
        n_train = max(1, min(n_train, n - n_val - 1))
    n_val = min(n_val, max(0, n - n_train))
    out = {}
    for i, g in enumerate(groups):
        out[g] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return out


def stable_seed(*parts) -> list:
    """Order-independent per-image seed material (resume-safe)."""
    return [config.RANDOM_SEED] + [zlib.crc32(str(p).encode()) for p in parts]

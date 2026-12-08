"""Find matched pairs of synthetic CXRs (SAME original image) where the object is PERIPHERAL in one and CENTRAL in the other,
print their IDs and save side-by-side comparison figures.

    python tools/compare_periphery_central.py            # full run (uses config.py paths)
    python tools/compare_periphery_central.py --demo     # sample data
    python tools/compare_periphery_central.py --n 8 --match size opacity shape

Pairs share as many of the chosen attributes as possible (default: size, opacity, shape), so the only big difference is depth.
Needs the stages up to statistical_analysis (paired_results.csv) to have been run.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--n", type=int, default=5, help="number of pairs")
    ap.add_argument("--match", nargs="*", default=["size", "opacity", "shape"])
    a = ap.parse_args()
    config.DEMO_MODE = a.demo
    config.refresh(); config.ensure_dirs()
    from pipeline import get_pairs
    from data.dataset_loader import load_pair
    from utils.image_utils import imread_gray, imread_mask, overlay_masks

    P = pd.read_csv(Path(config.ANNOT_DIR) / "paired_results.csv")
    M = pd.read_csv(Path(config.ANNOT_DIR) / "synthetic_metadata.csv").set_index("synthetic_id")
    cand = []
    for oid, g in P.groupby("original_id"):
        per, cen = g[g["distance_category"] == "peripheral"], g[g["distance_category"] == "central"]
        for _, p in per.iterrows():
            for _, c in cen.iterrows():
                score = sum(p[k] == c[k] for k in a.match)
                cand.append((score, c["norm_centroid_dist"] - p["norm_centroid_dist"], oid, p["synthetic_id"], c["synthetic_id"]))
    if not cand:
        sys.exit("No original image has both a peripheral and a central variant.")
    cand.sort(key=lambda t: (-t[0], -t[1]))
    chosen, used = [], set()
    for sc, gap, oid, sp, sc_id in cand:                    # one pair per original image
        if oid not in used:
            chosen.append((sc, oid, sp, sc_id)); used.add(oid)
        if len(chosen) == a.n:
            break
    pairs = {p.image_id: p for p in get_pairs(None, None)}
    rows = []
    out = Path(config.GRAPH_DIR) / "periphery_vs_central"; out.mkdir(parents=True, exist_ok=True)
    for sc, oid, sp, scid in chosen:
        gray, gt = load_pair(pairs[oid])
        fig, ax = plt.subplots(2, 4, figsize=(17, 8.6))
        for r, (label, sid) in enumerate((("PERIPHERAL", sp), ("CENTRAL", scid))):
            m = M.loc[sid]; pr = P.set_index("synthetic_id").loc[sid]
            mod = imread_gray(m["image_path"]); fb, _ = imread_mask(m["fb_mask_path"], gt.shape)
            pred = imread_gray(Path(config.PRED_DIR) / "modified" / m["split"] / f"{sid}_pred.png") > 127
            ax[r, 0].imshow(gray, cmap="gray"); ax[r, 0].set_title(f"Original: {oid}", fontsize=10)
            ax[r, 1].imshow(mod, cmap="gray"); ax[r, 1].plot(m["centroid_x"], m["centroid_y"], "o", color="yellow", mec="k")
            ax[r, 1].set_title(f"{label}: {sid}\n{m['shape']}, {m['size']}, {m['opacity']}, {m['quadrant']}", fontsize=9)
            ax[r, 2].imshow(pred, cmap="gray"); ax[r, 2].set_title("Predicted lung mask (modified CXR)", fontsize=10)
            ax[r, 3].imshow(overlay_masks(mod, gt, pred)); ax[r, 3].set_title(
                f"vs GT (green TP, red missed, blue extra)\ndepth {pr['norm_centroid_dist']:.2f} | dDice {pr['Dice_diff']:+.4f} | dHD95 {pr['HD95_diff']:+.2f}px", fontsize=9)
            for x in ax[r]: x.axis("off")
            rows.append(dict(original_image=oid, category=label.lower(), synthetic_image=sid, match_score=sc, shape=m["shape"], size=m["size"],
                             opacity=m["opacity"], quadrant=m["quadrant"], norm_centroid_depth=pr["norm_centroid_dist"],
                             Dice_diff=pr["Dice_diff"], HD95_diff_px=pr["HD95_diff"], synthetic_image_path=m["image_path"]))
        fig.suptitle(f"{oid}: object near the lung edge (top) vs deep in the lung (bottom)", fontsize=13)
        fig.tight_layout(); fig.savefig(out / f"compare_{oid}.png", dpi=200); fig.savefig(out / f"compare_{oid}.pdf"); plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(out / "periphery_vs_central_pairs.csv", index=False)
    print(df[["original_image", "category", "synthetic_image", "shape", "size", "opacity", "norm_centroid_depth", "Dice_diff", "HD95_diff_px"]].to_string(index=False))
    print("figures + CSV saved in", out)


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
from openpyxl import load_workbook
import config
from export import excel_export as ex
from export.presentation_summary import key_findings_lines
from visualization import plots as pl


def _fake():
    rng = np.random.default_rng(0)
    rows = []
    for o in range(4):
        for k in range(12):
            d = rng.normal(-0.01, 0.01)
            rows.append(dict(synthetic_id=f"o{o}_s{k}", original_id=f"o{o}", split="demo", shape=config.SHAPES[k % 5], size=list(config.SIZES)[k % 3],
                             opacity=list(config.OPACITIES)[k % 3], orientation=list(config.ORIENTATIONS)[k % 3], quadrant=config.QUADRANTS[k % 4],
                             norm_centroid_dist=rng.random(), norm_min_dist=rng.random() / 2, distance_category=["peripheral", "intermediate", "central"][k % 3],
                             Dice_original=0.97, Dice_modified=0.97 + d, Dice_diff=d, IoU_original=0.94, IoU_modified=0.94 + d, IoU_diff=d,
                             HD95_original=3.0, HD95_modified=3 - 10 * d, HD95_diff=-10 * d, NSD_original=0.95, NSD_modified=0.95 + d, NSD_diff=d))
    P = pd.DataFrame(rows)
    B = pd.DataFrame({"image_id": [f"o{i}" for i in range(4)], "status": "ok", "Dice": 0.97, "IoU": 0.94, "HD95": 3.0, "NSD": 0.95})
    return P, B


def test_excel_workbooks_have_required_sheets_and_pending_labels(tmp_outputs):
    P, B = _fake()
    R = {k: None for k in ["baseline", "metadata", "modified", "boundary", "paired", "stats_overall", "stats_factor", "stats_corr", "manifest",
                           "history", "clf_pred", "clf_report", "clf_perclass", "clf_confusion", "clf_overall", "clf_dist", "clf_info", "model_info", "validation"]}
    R.update(baseline=B, paired=P, state={})
    p1 = ex.export_segmentation_workbook(R, tmp_outputs / "s.xlsx")
    p2 = ex.export_foreign_body_workbook(R, tmp_outputs / "f.xlsx")
    p3 = ex.export_classification_workbook(R, tmp_outputs / "c.xlsx")
    assert len(load_workbook(p1).sheetnames) == 15 and len(load_workbook(p2).sheetnames) == 10 and len(load_workbook(p3).sheetnames) == 8
    ws = load_workbook(p3)["3_Test_Predictions"]
    assert "PENDING" in str(ws["A1"].value)
    ws = load_workbook(p1)["1_Original_Metrics"]
    assert ws.freeze_panes == "A2" and ws.auto_filter.ref                    # header row frozen + filter
    ws = load_workbook(p1)["3_Paired_Comparison"]
    assert ws.freeze_panes == "A4" and ws.auto_filter.ref                    # header below the explanatory note


def test_graph_export_png_and_pdf(tmp_outputs):
    P, B = _fake()
    pl.paired_comparison(P, B, "Dice", "t_dice"); pl.factor_box(P, B, "Dice", "shape", "t_shape"); pl.factor_grid(P, "HD95", "t_grid")
    for n in ("t_dice", "t_shape", "t_grid"):
        assert (config.GRAPH_DIR / f"{n}.png").stat().st_size > 5000 and (config.GRAPH_DIR / f"{n}.pdf").exists()


def test_key_findings_marks_pending_stages():
    R = {k: None for k in ["baseline", "metadata", "paired", "stats_overall", "stats_factor", "stats_corr", "boundary", "clf_overall", "clf_info"]}
    txt = "\n".join(key_findings_lines(R))
    assert txt.count("PENDING") >= 5

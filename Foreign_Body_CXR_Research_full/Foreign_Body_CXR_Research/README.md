# Foreign_Body_CXR_Research

Synthetic foreign-body insertion into chest X-rays, robustness of your **existing** `lung_model.h5`, a foreign-body
**quadrant classifier**, and **distance from the lung boundary** - CPU only, resumable, with Excel / graphs / Word report.

> **Status of the numbers.** `outputs_demo/` was produced from the **5 sample CXRs only** (pipeline test). It is *not*
> a full-dataset result and must not be quoted as a finding. Full-dataset results exist only after you run the pipeline on
> your dataset (below). Anything not run is labelled **PENDING** in every workbook/report.

## 1. What your `lung_model.h5` is (verified, not assumed)
Run `python main.py --stage inspect_model --demo` -> `outputs_demo/reports/model_inspection.json`. Verified: Keras functional model,
168 layers, 9.33 M parameters, input `(None,160,160,3)`, output `(None,160,160,1)`, final `Conv2D` with **sigmoid**, MobileNetV2 encoder
(`block_*` layers, depthwise convs) + `Conv2DTranspose` decoder with skip concatenations, saved loss name `combined_loss`.
It was **saved by Keras 3.13.2**, so you need TensorFlow >= 2.18 / Keras >= 3.8. It loads with `compile=False` (the custom loss is not needed).
Loading failures raise an error that prints the installed vs. saving versions - nothing is silently substituted.

**Preprocessing was recovered from `reference/MobileNetV2_training_script.py`** (your training script) rather than guessed:
grayscale -> `CLAHE(2.0,(8,8))` -> resize 160x160 -> /255 -> 3 channels; output threshold 0.5, close+open 5x5. `inspect_model`
also tests this empirically on your labelled pairs (CLAHE vs no CLAHE). Everything is in `config.py`; the **same** settings are used
for original and modified images.

## 2. Windows installation (no GPU needed)
1. Install **Python 3.11 (64-bit)** from python.org (tick "Add to PATH"). Python 3.10-3.12 also work.
2. Open PowerShell in this folder:
```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
3. Make sure `weights\lung_model.h5` exists (already included in the ZIP).
4. Check the CPU setup: `python main.py --stage inspect_model --demo`.
Intel integrated graphics is ignored; TensorFlow runs on the CPU. If `pip` cannot find a TensorFlow wheel, you are on 32-bit Python or Python >= 3.13.

## 3. Dataset layout and configuration
Keep the dataset **outside** this folder. Default (your pediatric data): `DATASET_LAYOUT = "single_folder"` with `D:\capstone_imp\FBA\pediatric_normal_single\pediatric_normal_single` (images `IM-0017-0001.png` next to masks `IM-0017-0001_mask.png`; results go to `D:\capstone_imp\FBA\FB_outputs`). For a train/val/test dataset set `DATASET_LAYOUT = "split_folders"` and `DATASET_ROOT`:
```
DATASET_ROOT/
  train/ <disease_category>/ cxr/*.png   masks/*.png
  val/   <disease_category>/ cxr/ masks/
  test/  <disease_category>/ cxr/ masks/
```
Also supported: `split/cxr + split/masks` (no categories) and a flat folder (masks named `<name>_1.png` or `_mask`). PNG/JPG/JPEG/TIFF.
Image and mask are paired by identical file name, by mask suffix (`_1`, `_mask`, ...) or by a unique trailing number
(`CXR_Images_240` <-> `CXR_Mask_240`). `validate_dataset` reports missing masks, orphan masks, duplicate IDs, unreadable files,
size mismatches and empty masks. Optional `PATIENT_ID_REGEX` makes splits patient-level.

**Leakage control:** every synthetic variant keeps the split of its original image; the classifier manifest is checked so that no original
appears in two splits. Robustness (Experiment A) runs on `EVAL_SPLITS = ["test"]` by default because the segmentation model was trained on train/val.

## 4. Order of steps
```powershell
python main.py --stage inspect_model --demo          # 0. verify model + preprocessing
python main.py --stage all --demo --classifier-weights none --epochs 4   # DEMO: whole pipeline on the 5 samples (~3 min, offline)
```
Full dataset (after editing `config.py`):
```powershell
python main.py --stage inspect_model
python main.py --stage validate_dataset
python main.py --stage baseline                  # Dice/IoU/HD95/NSD on original CXRs (test split)
python main.py --stage generate_synthetic --n-variants 24 --gen-mode controlled
python main.py --stage modified_segmentation     # same model/settings on modified CXRs
python main.py --stage boundary_distance         # Experiment C
python main.py --stage train_classifier          # Experiment B  (slow on CPU: see section 6)
python main.py --stage evaluate_classifier
python main.py --stage statistical_analysis
python main.py --stage export_results            # 3 workbooks, 18 graphs (PNG+PDF), panels, .docx, Key_Findings.txt
```
or `python main.py --stage all` (`--skip-classifier` leaves the classifier stages PENDING).

**Resuming / overwriting:** every stage appends results per image/batch to CSV, so an interrupted run continues where it stopped.
A completed stage is skipped with a warning; `--force` deletes that stage's outputs and recomputes. `export_results` warns before replacing workbooks.
Useful options: `--max-images N`, `--n-variants N`, `--seed S`, `--gen-mode random|controlled`, `--batch-size`, `--epochs`.

## 5. Outputs (`outputs/` for full runs, `outputs_demo/` for `--demo`)
* `excel/Segmentation_Results.xlsx` (15 sheets), `Foreign_Body_Analysis.xlsx` (10), `Classification_Results.xlsx` (8) - image-level rows, frozen headers, filters, charts.
* `graphs/01..18_*.png|pdf`, `graphs/panel_compare_*` (8-panel comparisons), `graphs/insertion_panels/`, `graphs/laterality_checks/`.
* `reports/Presentation_Results_Summary.docx`, `reports/Key_Findings.txt`, `reports/model_inspection.json`.
* `annotations/*.csv` (all raw tables), `synthetic_images/`, `synthetic_masks/`, `predictions/`, `classifier/`, `logs/`.

## 6. Classifier on CPU vs Google Colab
Training is an independent stage that needs only the synthetic images + `annotations/classifier_manifest.csv` (paths are relative to `outputs/`).
CPU works (frozen MobileNetV2 + small head, 160 px). To use Colab:
1. Locally: `python main.py --stage generate_synthetic` then `python main.py --stage train_classifier --manifest-only`.
2. Zip the project folder (including `outputs/synthetic_images`, `outputs/annotations`) and upload it to Colab (Runtime -> GPU).
3. In Colab: `!pip install -q -r requirements.txt` then `!python main.py --stage train_classifier --epochs 15` (`--demo` not used).
4. Download `outputs/classifier/` and `outputs/annotations/training_history.csv`, copy them back, then locally run `evaluate_classifier`, `statistical_analysis`, `export_results`.
Synthetic generation, segmentation, statistics, Excel and graphs never need a GPU. ImageNet weights need internet the first time; if unavailable the code warns loudly and falls back to random initialisation (recorded in `classifier_info.json`; use `--classifier-weights none` deliberately only for tests).

## 7. Conventions and honesty notes
* **Opacity** = synthetic compositing alpha `out=(1-a)*CXR + a*255`, not calibrated radiographic attenuation.
* **Object size** = fraction of the target lung's bounding-box height (`SIZES`), not fixed pixels. Objects must lie fully inside the chosen quadrant (margin 3 px); impossible combinations are **recorded as `failed_placement`** (never silently dropped).
* **Laterality:** standard display - patient right lung = image left (`PATIENT_RIGHT_ON_IMAGE_LEFT`). Check `graphs/laterality_checks/*.png` (the printed "R" marker and cardiac shadow should agree). **Upper/lower** = halves of each lung's own bounding box. Touching lungs are split at the minimum-thickness column.
* **Boundary distance:** holes are filled first; Euclidean distance transform to the external contour; min distance over object pixels, centroid distance, and normalisation by the lung's inscribed radius (0 = boundary, 1 = deepest). Categories (<=0.33 peripheral, <=0.66 intermediate, else central) are configurable, not clinical. No millimetres are reported (pixel spacing unknown).
* **Metrics:** HD95 is symmetric (max of the two directed 95th percentiles) in pixels; NSD tolerance `NSD_TOLERANCE_PX = 2` is configurable and not clinically validated; empty-mask rules are in `segmentation_metrics.py`. Difference = modified - original.
* **Statistics:** variants of one image are not independent. Paired tests use one mean per original image (Wilcoxon, paired t, Cohen's dz, rank-biserial); CIs are cluster bootstraps over original images; characteristic effects use within-image permutation tests with Holm and Benjamini-Hochberg correction; depth vs change uses Spearman with cluster CI plus a random-intercept slope when estimable. With < 6 originals a Wilcoxon test cannot reach p < 0.05.

## 8. Tests
`python -m pytest tests -q` (43 tests: model load + shapes, preprocessing, pairing, shapes, mask alignment, quadrant assignment, lung mask unchanged, boundary distance, Dice/IoU/HD95/NSD, classifier receives only images, Excel and graph export).

## 9. Layout
`main.py` CLI - `pipeline.py` stages - `config.py` - `models/` (segmentation wrapper, classifier) - `data/` (loader, preprocessing, lung regions) - `synthetic/` (shapes, generator, annotations) - `evaluation/` - `visualization/` - `export/` - `utils/` - `tests/` - `reference/` (your training script) - `sample_data/`.

## 10. Boundary-overlap experiment (objects that cross the lung boundary: 25 % / 50 % / 75 %)
```powershell
python main.py --stage boundary_all            # baseline + boundary_generate + boundary_segmentation + boundary_statistics + boundary_export
# or step by step:
python main.py --stage baseline                # skipped automatically if already done in this output folder
python main.py --stage boundary_generate       # --n-variants N = object combinations per image (default 8) x 3 overlap levels
python main.py --stage boundary_segmentation
python main.py --stage boundary_statistics
python main.py --stage boundary_export
```
Overlap % = share of the object's AREA inside the lung (`BOUNDARY_FRACTION_MEANS = "inside"`; set `"outside"` to invert). Each object is rendered at all three levels with the identical shape, size, opacity and orientation, so only the overlap (and therefore the position on the boundary) differs. Outputs: `excel/Boundary_Overlap_Results.xlsx` (20 sheets: metadata, original/modified metrics, paired Dice/IoU/HD95/NSD, groupings by overlap, shape, size, opacity, orientation, quadrant and boundary side, statistics), `graphs/boundary_overlap/*` (6 graphs + zoomed 25/50/75 panels), `reports/Boundary_Overlap_Key_Findings.txt`.

# Automated Network Rack Inventory (Team 5 — ECE492 IPCV, Fall 2026)

> **Final video (8–10 min):** [Watch on Google Drive](https://drive.google.com/file/d/1Sdydsj_7eRN_LOkyzt7z5D7CDl_AaKK1/view)

Given a photo of a network rack, this project detects the visible equipment (switches, patch panels, servers, routers, firewalls, PDUs, UPSs, empty slots and more — 12 classes), draws labelled boxes, and exports a per-class **inventory** as CSV and JSON. A fine-tuned **YOLOv8n** detector is compared with a **classical OpenCV contour baseline** using the same images and matching rule.

**Bottom line:** YOLOv8n localizes equipment far better than the classical baseline (F1 0.761 vs 0.087), but the proposal target of **0.75 mAP@0.5 was not reached** (test mAP@0.5 = 0.423). Class recognition is the main weakness (routers, firewalls, PSUs, servers). The data audit also found the test set is **not fully independent** of train/validation (details below), so all scores should be read as optimistic.

---

## 1. Setup

**Requirements:** Python **3.12 or newer** (the pinned `torch==2.15.0` and `numpy==2.5.4` have no wheels for Python ≤ 3.11). CPU is enough; no GPU is needed for evaluation or inference.

```bash
git clone <this-repo-url>
cd Team5-Rack-Inventory
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The trained model is included at `model/best.pt` (6.3 MB), so nothing else needs to be downloaded for the quick check or inference. Exact original versions are recorded in `results/environment.json`.

*Tested on 2026-11-25 in a clean Linux x86_64 environment with Python 3.12: install took ~6.5 min (mostly the PyTorch download); both commands below passed. See `results/reproducibility_check_2026-11-25.json`.*

## 2. Quick evaluation (≈ 20 seconds after install)

Run from the repository root:

```bash
python src/test_metrics.py        # known-answer tests for IoU matching and label handling → prints PASS
python src/evaluate_sample.py     # real model + OpenCV baseline on 4 included test images
```

`evaluate_sample.py` writes `sample_evaluation/metrics.json`. Expected YOLO counts: localization TP/FP/FN = 52/24/38, class-aware = 40/36/50 — identical to these four images' rows in the full-test results. The four images were chosen *after* evaluation (two hard, two easy) to demonstrate execution; they are **not** an unbiased benchmark.

## 3. Run inference (inventory) on images

```bash
python src/inventory.py sample_data/test/images --output demo_inventory
python src/inventory.py /path/to/your_rack.jpg --output my_inventory     # your own photo or folder
```

Use a new output folder each time. Output: `annotated/` images, `detections.csv` (one row per box), `inventory_counts.csv` and `inventory.json` (counts per class per image), and `export_validation.json` (checks that CSV/JSON counts equal the drawn boxes). Counts are *predicted visible categories*, not verified asset identities. Empty and Closed Unit are kept as categories.

## 4. Full-dataset evaluation (optional, slower on CPU)

Download the **Rack_devices** dataset (YOLO format) from [Roboflow Universe](https://universe.roboflow.com/geethikas-workspace-q5fsg/rack_devices) and arrange it as `<PROJECT>/rack_devices_yolo/{train,valid,test}/{images,labels}`. The original PF3 baseline run must be at `<PROJECT>/runs/detect/runs/rack_inventory/yolov8n_baseline/`.

```bash
python src/complete_project.py --project /path/to/PROJECT --output reproduced_run
```

This audits the data, selects thresholds on **validation only**, evaluates the fixed checkpoint on test, and verifies that source files were not modified. Matching is greedy one-to-one at IoU ≥ 0.5. Use the same dataset version; a newer Roboflow export may give different numbers.

## 5. Main results (test split, 63 images, 12 classes)

**Against the success threshold (mAP@0.5 ≥ 0.75 — not met):**

| Evaluation | Images | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|
| Historical PF3 test record (preserved) | 63 | 0.4230 | 0.2615 |
| Follow-up evaluation, same checkpoint | 63 | 0.4262 | 0.2595 |
| 4 train-duplicate test images removed | 59 | 0.4107 | 0.2512 |

**Against the classical baseline (class-agnostic localization, IoU ≥ 0.5, same images):**

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| OpenCV contour baseline (Canny 50/150, blur 3) | 0.064 | 0.137 | 0.087 |
| YOLOv8n (conf 0.25, NMS IoU 0.45) | 0.711 | 0.819 | **0.761** |
| YOLOv8n, class-aware (class must also match) | 0.599 | 0.690 | 0.642 |

**Per class (test, operating point conf 0.25):**

| Strong | F1 | Medium | F1 | Weak | F1 |
|---|---:|---|---:|---|---:|
| Patch Panel | 0.76 | Empty | 0.57 | Server | 0.35 |
| Switch | 0.73 | Storage Unit | 0.56 | Gateway | 0.21 |
| Closed Unit | 0.68 | UPS | 0.47 | Router | 0.10 |
| | | PDU | 0.41 | Firewall / PSU | 0.00 |

Full tables: `results/per_class_test_results.csv`, `results/class_agnostic_test_comparison.csv`, PR/confusion plots in `results/ultralytics_test/`. The 0.4262 follow-up is not a training improvement; it is the same checkpoint with a documented evaluator.

## 6. Failure analysis

* **Failure examples:** `results/failure_examples/failure-{1,2,3}.jpg` (left = labels, right = predictions). Worst: rack-656 (three racks side by side, 60 small objects: 26 TP / 22 FP / 34 FN) and rack-117 (router stack misclassified: 3 TP / 13 FP / 16 FN).
* **By condition** (`results/condition_subset_metrics.json`; tags from visual review of the raw test images in `results/condition_review.csv`):

| Condition (test images) | n | Class-aware F1 | Localization F1 |
|---|---:|---:|---:|
| All | 63 | 0.641 | 0.761 |
| Cable occlusion | 31 | 0.633 | 0.776 |
| Angled view | 18 | 0.646 | 0.775 |
| Glare / poor lighting | 16 | 0.620 | 0.736 |
| None of the three | 13 | 0.615 | 0.693 |

* **Interpretation:** the planned conditions change F1 only slightly (lighting is worst, −0.02 to −0.03). The bigger gap is between localization (0.76) and class-aware (0.64) F1: the model usually finds the box but **confuses device types**, especially rare, visually similar 1U units (router vs. switch vs. firewall vs. gateway). Rare classes have very few training examples (`results/audit/class_support.csv`). Very dense multi-rack scenes and rear views (validation rack-876) cause many misses. These are evidence-based hypotheses, not controlled ablations.

## 7. Data audit and reliability

* **Confirmed train→test duplicates:** 4 test images are the same photographs as training images under different file names (`report_figures/duplicate-*.jpg`). Removing them lowers mAP@0.5 from 0.426 to 0.411.
* **Additional same-rack pairs found visually** (`results/audit/additional_overlap_findings.json`, `report_figures/same_rack_pairs_found_visually.jpg`): 2 validation↔test pairs (rack-669/d565cb55, rack-168/bcde81db) and 3 test↔test pairs (rack-164/175, rack-234/279, rack-296/935). They are crops or rescales, so the automatic perceptual-hash check (distance ≤ 3) **missed them** (distances 5–33). Validation-based threshold selection is therefore not fully independent of test.
* **Within-split duplicates:** 9 train↔train and 1 valid↔valid near-identical pairs.
* **Label quality:** of 20 inspected train/validation images, 9 look fully correct and 11 have partial issues (missed devices, e.g. shelf-mounted gear; overlapping or questionable Closed Unit/Empty boxes; routers labelled Server). See `results/audit/manual_label_review.csv`.
* One duplicated ground-truth row is removed by the evaluator; no original label file is edited.
* **Conclusion:** the promised rack-grouped split was not achieved. A rack-grouped re-split is the most important next step before claiming generalization.

## 8. Repository layout (pipeline stages)

| Stage (from plan) | File |
|---|---|
| 1. Dataset audit | `src/dataset_audit.py` — label checks, duplicate hashes, manifest, review samples |
| 2. Classical baseline | `src/classical_baseline.py` — grayscale → Gaussian blur → Canny → contours → geometric filter → NMS |
| 3. Transfer learning | done in PF3; checkpoint `model/best.pt`, config `model/original_training_args.yaml`, log `model/original_training_log.csv` |
| 4. Inference + inventory | `src/inventory.py` (CLI), `src/inventory_export.py` (boxes, annotated images, CSV/JSON) |
| 5. Evaluation | `src/evaluation.py` (prediction + one-to-one matching), `src/complete_project.py` (full reproducible run) |
| Shared / tests | `src/common.py`, `src/test_metrics.py`, `src/evaluate_sample.py` |

Other folders: `results/` (metrics, figures, failure cases, audit), `report_figures/`, `sample_data/` (4 test images + labels), `docs/` (technical report PDF, PF4 instructions), `history/` (project history). No local paths are hard-coded; all paths are command-line arguments or relative to the repository root.

## 9. Changes from the plan (honest list)

* Training (PF3) used seed 0 and default Ultralytics augmentation instead of seed 42 and the controlled augmentation ranges in the plan.
* Augmentation and 640-vs-960 ablations and a YOLOv8s comparison were **not run** (time/compute); no results are claimed for them.
* The rack-grouped split was not achieved (see §7).
* The test split was already evaluated in PF3, so it is not a blind final test.

## 10. Project history

* `history/PF1_Proposal.pdf` (.docx) — Stage 1 proposal (problem, data, 0.75 mAP@0.5 target)
* `history/PF2_Final_Plan.pdf` (.docx) — Stage 1 final planning document (pipeline, protocols, milestones)
* `history/PF3_Student_Response.txt` — **Stage 2 written response** to the AI critique (unchanged)
* `history/PF3_Gemini_Critique.txt`, `history/PF3_AI_Review_Prompt.txt` — the AI review and the exact prompt
* `history/PF3_Update_Slides.pdf`, `history/PF3_Video_Transcript.txt` — PF3 project update

## 11. How we used AI

* **Gemini** reviewed our plan and PF3 update (Stage 2). We accepted its push for a dataset audit, the classical baseline and better evaluation, and rejected its misreading of a provisional milestone as the final deadline (see `history/PF3_Student_Response.txt`).
* **ChatGPT (Codex)** helped write the audit, baseline, evaluation and export code, run the evaluation, and draft the technical report. **Claude** helped check reproducibility in a fresh environment and draft the README and video materials.
* **Where AI misled us, and how we caught it:** (1) Our earlier AI-assisted results treated the 63 test images as independent; the duplicate audit and side-by-side image checks found 4 copied training photos. (2) The AI-written hash-based audit reported only those 4 pairs; visual review found 5 more same-rack pairs it could not detect (crops/rescales). (3) The `requirements.txt` prepared with AI assistance had only been tested on the original machine; a clean install showed it fails on Python 3.10 and needs ≥ 3.12. (4) AI metrics code was checked with known-answer tests (`src/test_metrics.py`), and the 4-image sample run was cross-checked against the full-test per-image results.

## 12. Data attribution and license

Dataset: *Rack_devices*, Geethika's Workspace, Roboflow Universe — CC BY 4.0. The sample images and labels are original dataset material. Model weights derive from Ultralytics YOLOv8n (AGPL-3.0); library use follows upstream terms. No new independent hold-out data is claimed.

# MG-SNN (Zhang) Evaluation Report & Comparison vs. Conv-SNN

## 1. Environment & Run Summary
* **Method:** Zhang et al. `MG-SNN` (indirect temporal-coding motion extractor, `100 x 120`, `144,000,000` weights) adapted to `Tagged_data` (`splits.json`) via `mg_snn_adapter.py` & `run_mgsnn_benchmark.py`
* **Device:** `cuda` (Google Colab Pro GPU)
* **Epochs:** `3` (`~14,588.9s` / `~4.05h` per epoch on `66,884` training frames)
* **Final Train MAE:** `0.05`

---

## 2. Final Test Set Evaluation (`16,621` frames across 19 unseen recordings)

| Metric | Value |
| :--- | :--- |
| **Test Mask MAE** | `0.17` |
| **Accuracy** | `77.80%` |
| **Precision** | `73.00%` |
| **Drone Recall** | `61.65%` |
| **F1-Score** | `66.85%` |
| **False Alarm (FPR)** | `13.00%` |
| **Inference Speed** | `27.41 ms / frame` (motion-mask stage only, before any secondary detector) |

### Confusion Matrix (Test Set)

| | Predicted: Drone | Predicted: Non-Drone |
| :--- | :---: | :---: |
| **Actual: Drone** | `TP = 3,720` | `FN = 2,314` |
| **Actual: Non-Drone** | `FP = 1,376` | `TN = 9,211` |

---

## 3. Head-to-Head Comparison on `splits.json` (`19` Test Recordings)

| Criterion | Approach 1: `Conv-SNN` (Direct, `SpikingJelly`) | Approach 2: `MG-SNN` (Indirect, Zhang) |
| :--- | :---: | :---: |
| **Input Resolution** | `320 x 180` | `100 x 120` |
| **Parameters** | `~23,000` | `144,000,000` |
| **Train Time / Epoch (`cuda`)** | `~536s` (`~9` min) | `~14,589s` (`~4` hours) |
| **Test Accuracy** | **`90.01%`** | `77.80%` |
| **Test Precision** | **`89.17%`** | `73.00%` |
| **Test Drone Recall** | **`83.21%`** | `61.65%` |
| **Test F1-Score** | **`86.09%`** | `66.85%` |
| **False Alarm (FPR)** | **`5.97%`** | `13.00%` |
| **Inference Speed (`cuda`)** | **`1.56 ms / clip`** (`200 ms` clip) | `27.41 ms / frame` (`50 ms` frame + secondary detector) |

---

## 4. Scientific Explanation of the Performance Gap
1. **Domain mismatch (RGB video vs. sparse DVS events):** `MG-SNN` was designed for continuous grayscale video (`VMD`), whereas `Tagged_data` consists of sparse event streams with tiny targets.
2. **No secondary detector stage:** In Zhang's paper, `MG-SNN` feeds into a heavy secondary detector (e.g. `YOLOv5-x`) that filters out residual mask noise. Evaluating the `MG-SNN` mask directly counts leaked background noise as false positives (`13.00%` FPR).
3. **Training budget (`3` vs. `20` epochs):** Zhang's original `train.py` uses `20` epochs. Due to the `144M` flat weight matrix taking `~4h` per epoch on `66,884` frames, `3` epochs (`~12h`) were run.
4. **Structural `100 x 120` bottleneck:** Downsampling `1280 x 720` to `100 x 120` reduces distant drones to `~1` pixel, directly causing the low `61.65%` recall (`2,314` missed drone frames).

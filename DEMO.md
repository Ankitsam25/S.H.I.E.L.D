# SHIELD: live driver drowsiness monitor

- `run_web.bat`: browser demo at http://127.0.0.1:8000 (video stays on this computer)
- `run.bat`: desktop window. Keys: Q quit, R recalibrate, M mute
- `python src/app.py --video file.mp4 --save out.mp4`: run on a recording

## Setup (Windows)
1. Install Python 3.12: `winget install Python.Python.3.12`
2. On GitHub choose Code > Download ZIP, then extract the ZIP.
3. Double-click `run_web.bat`. The first run installs the libraries (internet needed, several minutes). If Windows shows a security warning for a downloaded file, choose Run.
4. When the browser opens, press Start camera and look straight ahead for 8 seconds.

The dataset is not included; only training needs it.

## Online version (`site/`)
The same monitor in JavaScript: it runs fully in the visitor's browser, so no video is uploaded. Deploy it as a Render Static Site:
- Build command: `cp models/*.onnx models/*.task site/`
- Publish directory: `site`

`site/engine.js` is a port of `src/engine.py`; change both together.

## How it decides
MediaPipe finds the face. EyeNet and the landmark eyelid score must agree that the eyes are closed.
The alarm sounds when the eyes stay closed for 1 s, or on a slow closure (0.3 s or more) while PERCLOS is 15% or higher.
A yawn is a wide open mouth for 1.2 s. PERCLOS of 8%, a dropped head for 2 s, or 3 yawns in 5 minutes give a warning. Limits are at the top of `src/engine.py`.
The paper's SHIELD network is shown for information only and never triggers the alarm.

## Measured results
| Test | Result |
|---|---|
| SHIELD, paper's split (all 59 test people are also in training) | 99.56% accuracy |
| SHIELD, unseen people (60 people, 5 folds) | 55.2% accuracy, AUC 0.58 |
| EyeNet, unseen photos | 99.0% accuracy (99.4% before the glasses training) |
| Closed eyes of glasses wearers kept out of training, some frames without glasses (full rule) | 37 of 38 caught (32 before); 1 of 28 half-open or partly hidden eyes called closed |
| Open-mouth yawns in the dataset | 17 of 17 frames above the limit (8 before) |

The glasses frames were labelled by eye by one reviewer, and the yawn limit was chosen on the same 17 frames, so treat both as small checks.
The closed-eye limit (0.74) was chosen on 664 dataset frames, of which the 65 ambiguous ones were labelled by eye.
SHIELD here is a retraining with landmark crops, dimming augmentation, partly frozen encoders and 4 half-epochs, not the paper's exact recipe.
Not tested in a moving car, at night with infrared, or with sunglasses. Research prototype: do not rely on it while driving.

## Reproduce
`prepare_data.py`, `prepare_eyes.py`, `eyenet.py`, `eval_glasses.py`, `train.py --fold random|0..4|final`, `export_onnx.py`, `summary.py`, `test_engine.py` (all in `src/`).

# Factory Vision Station

<!-- LIVE_SITE_OVERVIEW:START -->
## Live Demo & Web Showcase

> **Live Site:** [https://tabishsyed777.github.io/factory-vision-station/](https://tabishsyed777.github.io/factory-vision-station/)  
> *Pass the clear frames. Escalate the uncertain ones.*

This repository includes a self-contained, zero-build static web showcase published automatically to **GitHub Pages** from [`site/`](site/) via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

### What's Inside the Live Page
- **Interactive Experience:** Filterable per-lighting evaluation matrix (`bright`, `dim`, `side`, `overall`) from `factory-vision demo --force` (1.8ms mean CPU latency, 0 false rejects).
- **Architecture & Capabilities:** Animated end-to-end SVG pipeline diagram, core engineering guarantees, and intended buyer/user personas.
- **Transparent Readiness & Quickstart:** Clear separation between verified local/benchmark evidence and remaining production milestones, plus copyable CLI setup commands.
- **Production Frontend Standards:** Responsive desktop/tablet/mobile layout, `prefers-reduced-motion` support, light/dark readability, OpenGraph & Twitter Card metadata, canonical URL, inline SVG favicon, `robots.txt`, and optimized portrait loading (`loading="lazy"`, `decoding="async"`).
- **Important Disclosure:** The GitHub Pages site runs entirely client-side as an interactive browser demo backed by real repository artifacts and rule models. Run the Python stack locally (see below) for full backend execution.

### Deployment & Verification
- **Source:** `site/index.html`, `site/assets/tabish-syed.jpg`, `site/robots.txt`, `site/.nojekyll`
- **CI/CD:** `.github/workflows/pages.yml` deploys automatically on pushes to `main` touching `site/**` or the workflow file (`workflow_dispatch` supported).
- **Manual Redeploy:** `gh workflow run pages.yml -R tabishsyed777/factory-vision-station --ref main`

### About the Founder
**Tabish Syed** — AI Agent Architect · Founder of Factory Vision Station  
- **Phone:** [+91 78750 12501](tel:+917875012501)  
- **Email:** [tabishsyed05@gmail.com](mailto:tabishsyed05@gmail.com?subject=Inquiry%20%E2%80%94%20Factory%20Vision%20Station)  
- **LinkedIn:** [linkedin.com/in/tabish-syed-52970325b](https://www.linkedin.com/in/tabish-syed-52970325b/)

---
<!-- LIVE_SITE_OVERVIEW:END -->


[Browse the file guide](FILES.md)

**Try the workflow** — Inspect synthetic factory frames and see which uncertain predictions need a second look from a person.

After setup, run `make demo`. Use a scratch checkout because the demo passes `--force`. Compare the review queue with the generated labels. Real camera performance requires a separate validation set.

A camera sees a possible defect. This station separates clear predictions from uncertain frames and gives inspectors a queue for decisions. Start with synthetic frames on a laptop.

**Python  ·  computer-vision  ·  opencv**   |   Local prototype   |   [Tests](tests/)

### What to try

Run the camera-free demo and compare the [lighting results](#demo-results). The model missed two of eight defective items under bright light. Inspect those cases before looking at overall accuracy.

> **Before using real data**  
> Use this prototype for experiments only. Verify physical item IDs across splits before training, check camera provenance and validate the captured frame count. A disconnected camera can end a run without an error status.

```
 camera ──► OpenCV ──► CLAHE + normalise ──► TinyCNN ──► Pass / Reject / Uncertain
                                                              │
                                              uncertain frame ▼
                                                     inspector screen
                                                              │
                                                    decisions.jsonl
                                                              │
                                              apply-decisions ──► retrain
```

## Quick start (no camera required)

The demo generates synthetic product frames under bright, dim and side lighting,
splits by item, trains the model and writes a per-lighting evaluation report.

```bash
git clone https://github.com/tabishsyed777/factory-vision-station.git
cd factory-vision-station
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[headless,ui,dev]'       # Pi / headless; use '.[camera,ui,dev]' for a desktop window
factory-vision demo --force
```

The demo writes to `data/demo/`:

- `data/demo/manifest.csv` - every frame with item ID, label, split and lighting
- `data/demo/models/tiny_cnn.npz` - weights plus preprocessing/calibration metadata
- `data/demo/artifacts/eval/eval_report.md` - per-condition metrics
- `data/demo/artifacts/eval/eval_report.json` - full metrics and per-frame predictions

Run the station against the demo model with synthetic frames:

```bash
factory-vision --data-dir data/demo --model-path data/demo/models/tiny_cnn.npz \
  run --source synthetic --headless --max-frames 20
```

## Collecting and labelling real images

Use a unique **item ID** for each physical product. Every frame from that item
stays in one split.

```bash
# Camera frames (falls back to synthetic only when --source auto finds no camera)
factory-vision collect --item-id A001 --label good      --lighting bright --count 20
factory-vision collect --item-id A002 --label defective --lighting bright --count 20

# Repeat for dim and side lighting, then group-split and train
factory-vision split --test-fraction 0.2 --val-fraction 0.2 --seed 42
factory-vision train
factory-vision eval --split test --output artifacts/eval
```

Frames are stored under `data/raw/<item-id>/` and indexed in
`data/manifest.csv`. Labels can be corrected with:

```bash
factory-vision relabel --frame-id A001-bright-1a2b3c4d5e --label defective
```

By default `split` keeps existing assignments and only places new item IDs, so
re-running it cannot move a test item into training. Use `split --resplit` to
deliberately regroup everything.

`split` assigns whole item IDs, never individual frames:

- `train` - model fitting
- `val` - threshold calibration and early stopping
- `test` - held-out evaluation only

`split_records()` validates that no item ID appears in more than one split. The
retraining step also refuses to import an inspector frame whose item is in the
test split.

## Running the station

```bash
# Camera 0, with the OpenCV preview window
factory-vision run --source camera --item-id A100

# Headless deployment; uncertain frames still go to the inspector queue
factory-vision run --source camera --item-id A100 --headless

# Force a known lighting condition instead of the automatic tag
factory-vision run --source camera --lighting side
```

The station shows a colour-coded overlay (green Pass, red Reject, amber
Uncertain) with the defect probability and frame latency. Press `q` or Escape to
quit. If `opencv-python-headless` is installed, use `--headless`.

## Inspector screen

```bash
factory-vision inspect --port 8501
```

This starts a local Streamlit screen. It shows the uncertain frame, its score,
the uncertain band and lighting tag. The inspector chooses **Good**,
**Defective** or **Unusable** and may add a note.

- Queue: `data/inspector/queue.jsonl`
- Human decisions: `data/inspector/decisions.jsonl`
- Saved uncertain frames: `data/inspector/frames/`

To retrain with those decisions:

```bash
factory-vision train --with-inspector
```

The retraining merge adds decided frames to `train` (or to `val` if the item
already belongs there) and skips `unusable`, missing and test-set frames. All
decisions remain on disk for audit.

## Lighting test protocol

For a meaningful comparison, keep the camera, lens, exposure and product
distance fixed. Change only the illumination:

1. **Bright** - diffuse ring/front light at the normal inspection level.
2. **Dim** - lower the light level (do not change camera exposure), so noise
   and low contrast are exercised.
3. **Side** - a raking light from one side, creating a gradient and shadows.

Photograph each test item under every condition. The manifest stores the
condition per frame, and `eval` groups the report by it. The model is trained on
the same kinds of lighting variation in the training items, but the test items
remain unseen.

### Demo results

These numbers are from the synthetic demo (`factory-vision demo --force`) and
are **not** a claim about real-world accuracy:

| Lighting | Frames | Good | Defective | Missed defects | False rejects | Uncertain | Latency mean | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bright | 16 | 8 | 8 | 2 (25.0%) | 0 (0.0%) | 0 (0.0%) | 2.2 ms | 6.9 ms |
| dim | 16 | 8 | 8 | 0 (0.0%) | 0 (0.0%) | 3 (18.8%) | 1.9 ms | 4.9 ms |
| side | 16 | 8 | 8 | 0 (0.0%) | 0 (0.0%) | 1 (6.2%) | 1.3 ms | 2.4 ms |
| overall | 48 | 24 | 24 | 2 (8.3%) | 0 (0.0%) | 4 (8.3%) | 1.8 ms | 4.2 ms |

### Metric definitions

- **Missed defect** - a defective frame shown as Pass. Rate is over defective frames.
- **False reject** - a good frame shown as Reject. Rate is over good frames.
- **Uncertain rate** - frames in the uncertain band, over all frames.
- **Defective not rejected** - missed + uncertain defective frames, over defective frames (in JSON).
- **Frame latency** - image read excluded; preprocessing, model forward pass and decision included, measured per frame after a warm-up. p95 is reported as well as the mean.

Wilson confidence intervals for each rate are included in `eval_report.json`.

## Model and decision logic

`TinyCNN` is a 64x64 grayscale convolutional network:

- 3 convolution stages (8, 16, 24 filters), two 2x2 max-pooling stages
- 32-unit dense head and a single defective logit
- ~200k parameters, pure NumPy inference/backpropagation
- He initialisation, Adam, class-balanced BCE, augmentation (flips, small gains, noise)

Training calibrates two thresholds on the validation split by minimising a
cost that weights missed defects more heavily than false rejects and uncertain
frames. The resulting model metadata stores:

- `pass_threshold`, `reject_threshold`
- preprocessing `mean` / `std`, input size
- validation AUC, calibration metrics and training history

The decision is:

```text
P(defective) <= pass_threshold      -> Pass
P(defective) >= reject_threshold    -> Reject
otherwise                           -> Uncertain
```

A weak model will legitimately route most frames to a human instead of guessing.

## Raspberry Pi deployment notes

Recommended: Raspberry Pi 4/5 with 4 GB+ RAM, a global-shutter USB camera (or
Camera Module 3), a diffused front light, a switchable side light and a rigid
fixture that keeps distance and angle fixed.

```bash
sudo apt update
sudo apt install -y python3-venv python3-opencv libatlas-base-dev
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[headless,ui]'
```

Use a USB camera for the simplest `cv2.VideoCapture(0)` setup. For a CSI
camera, expose it through a V4L2/GStreamer pipeline or a Picamera2 adapter, then
point `OpenCVCameraSource` at the resulting device. A headless install cannot
open an OpenCV preview window; use `--headless` and the Streamlit inspector.

Keep the whole system offline. If you need to install packages on the Pi,
pre-download wheels on a connected machine and use `pip install --no-index
--find-links wheels/ ...`.

Example systemd unit for the station:

```ini
[Unit]
Description=Factory Vision Station
After=network.target

[Service]
User=pi
WorkingDirectory=/home/pi/factory-vision-station
ExecStart=/home/pi/factory-vision-station/.venv/bin/factory-vision --config configs/station.yaml run --source camera --headless
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

## Configuration

Edit `configs/station.yaml` for camera index, data/model paths, uncertain-frame
storage, training hyperparameters, split fractions and calibration costs.

```bash
factory-vision doctor                 # check OpenCV, model, manifest and UI deps
factory-vision summary                # manifest and inspector counts
factory-vision --config configs/station.yaml eval --split test
```

## Project layout

```
factory-vision-station/
├── configs/station.yaml
├── src/factory_vision/
│   ├── camera.py        # OpenCV camera and synthetic sources
│   ├── dataset.py       # manifest, grouped split, image arrays
│   ├── decision.py      # Pass / Reject / Uncertain thresholds
│   ├── demo.py          # synthetic end-to-end demo
│   ├── evaluation.py    # per-frame latency and evaluation
│   ├── imaging.py       # OpenCV preprocessing, augmentation, overlay
│   ├── inspector.py     # queue and decision store
│   ├── inspector_app.py # Streamlit inspector screen
│   ├── metrics.py       # per-lighting metrics and report formatting
│   ├── model.py         # TinyCNN, calibration and training
│   ├── retraining.py    # safe merge of inspector decisions
│   ├── station.py       # live station loop
│   └── synth.py         # deterministic synthetic product/lighting generator
├── tests/
└── pyproject.toml
```

## Tests

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests
```

The tests cover grouped splitting, decision bands, inspector queue persistence,
metric arithmetic, model forward/backward, calibration, station-to-inspector
routing, test-set protection during retraining, and a small end-to-end demo.

## Limitations and safety

This is a single-product, binary visual screening station, not a safety-critical
certification system. It does not segment or localise defects. Real accuracy
depends on a representative labelled dataset, fixed optics/lighting, and
periodic review of false accepts. Always keep a human inspector for uncertain or
high-risk cases, and validate against the actual product, camera and lighting
before deployment.

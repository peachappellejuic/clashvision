# clashcv

A Clash Royale computer-vision stack modelled on
[KataCR](https://github.com/vegetableleaf/KataCR). It takes only the phone screen
as input and produces a structured game state: units with team and tile
position, hand cards, elixir, tower HP, the cards you played, and a reward.
An agent can then act on that state through `adb`.

KataCR uses JAX and PaddleOCR. This project uses **PyTorch + Ultralytics
YOLOv8**, so it's easier to install and runs on CPU or GPU.

```
 phone ──scrcpy/adb──▶ frame
                         ├─ arena  ─▶ YOLOv8 combo detector ─▶ side (ally/enemy) ─▶ IoU tracker ─┐
                         ├─ hand   ─▶ card classifier (ResNet18 / templates)                   ├─▶ GameState
                         ├─ elixir ─▶ bar-fill reader                                          │   + Action
                         ├─ towers ─▶ HP bar-fill reader                                       │   + Reward
                         └─ timer  ─▶ OCR (Paddle/Easy/Tesseract)                              ┘
                                                                     │
                                       RuleAgent / Decision Transformer ─▶ adb tap (card, tile)
```

| KataCR | here |
|---|---|
| `build_dataset/generator.py` (synthetic data) | `clashcv/generation/generator.py` |
| `yolov8/` + `combo_detect.py` | `clashcv/detection/` (multi-model merge + tracker) |
| `classification/` ResNet cards / elixir | `clashcv/classification/cards.py`, `perception/gauges.py` |
| `ocr_text/` PaddleOCR | `perception/gauges.py::TimerOCR` |
| `policy/perceptron` SARBuilder | `perception/sar.py` (`Perceiver`, `ActionDetector`, `RewardTracker`) |
| `policy/offline` StARformer / DT | `policy/offline.py` (`build_episode`, `train_dt`) |
| `interact/` phone control | `capture.py`, `policy/control.py` |

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest            # all procedural (no game assets needed)
```

## Pretrained models (quickest start)

```bash
python -m clashcv download-weights      # -> weights/best.pt, cards.pt, best_int8_openvino_model/ (~80 MB, checksummed)
python -m clashcv annotate match.mp4 labelled.mp4 --weights weights/best.pt --cards weights/cards.pt
```

If the release is unavailable, copy `best.pt` and `cards.pt` from the training
machine into one folder. From this checkout run
`python -m clashcv download-weights --from-dir "PATH_TO_FOLDER"`.
This checks both files against the pinned v0.2.0 SHA-256 hashes before installing
either into `weights/`. It skips the optional OpenVINO archive. A mismatch
may indicate a different checkpoint. Ask the trainer to confirm the version.
`--force` allows replacing existing files and always checks the incoming hashes.

If the repo is private (collaborators), the download needs a GitHub login. It
uses `$GITHUB_TOKEN` / `$GH_TOKEN`, or `gh auth token` if you have the GitHub
CLI logged in. A fine-grained token with read-only **Contents** access to this
repo is enough. Or download the two files from the Releases page and put them in
`weights/`.

| file | model | trained on | classes |
|---|---|---|---|
| `best.pt` | YOLOv8s arena detector | [KataCR dataset](https://github.com/wty-yy/Clash-Royale-Detection-Dataset) + frames from newer matches + synthetic, ~59k images | 398 (units, evolutions, heroes, towers and bars × ally/enemy) |
| `best_int8_openvino_model/` | same detector, OpenVINO INT8, 640×416 input | calibrated on training frames | 398. About 15 ms a frame vs 98 ms for `best.pt` on a laptop CPU |
| `cards.pt` | ResNet18 hand-card classifier | synthetic crops from card art + real crops of 11 cards | 178 (all 177 cards incl. evolutions + `empty`) |

How the detector compares with v0.1.0 (mAP50, on samples of the test frames):

| test | v0.1.0 | v0.2.0 |
|---|---|---|
| 7 newer matches kept out of training | 0.50 | 0.82 |
| KataCR's own held-out frames | 0.94 | 0.84 |

Limits: on 159 troops labelled by hand in those newer matches, it named 109
(69%) correctly, missed 34 and got the rest wrong. It often misses Golden
Knight, Royal Ghost, Monk, Barbarians and Princess, and can call skeletons
goblins. Some rare evolutions had few examples or none for one side, and
Vines, Zap and several new evolutions couldn't be tested. Most labels for the
newer matches were made by a model and partly checked by hand, so treat the
scores as a guide. If you only need the older troops, v0.1.0 is still on the
Releases page. Most cards in the card classifier were learned from card art
only, so check them on your own footage. To
train your own models, follow the Workflow section.

## Speed (live play)

Use the INT8 model for live play: `--weights weights/best_int8_openvino_model`.

| per frame, Intel Core Ultra 5 226V CPU | before | now |
|---|---|---|
| detector | 107 ms (`best.pt`) | 30 ms (INT8 OpenVINO) |
| card classifier | 37 ms every frame | ~0 ms (only re-runs on a slot whose crop changed) |
| whole `run` on 90 frames, incl. JPEG decode + mp4 write | 4.0 fps | 11.0 fps |

- **Live sources** (`/dev/videoN`, camera index, `adb`, `screen:`) are read on
  a background thread, and each loop takes the newest frame. If processing
  falls behind, old frames are dropped instead of queueing, so the overlay
  stays in sync with the game. Pass `--all-frames` to process every frame.
  Video files and folders still process every frame.
- **Make your own fast model** from a `.pt` you trained:
  `python -m clashcv export-det best.pt --data data/cr/data.yaml`. INT8 needs a
  dataset to calibrate on; `--fp16` doesn't need one but is only ~1.4× faster.
  The input shape matches the arena crop (640×416), not a square 640×640.
- **GPU:** with a CUDA GPU, `best.pt --device 0` is fastest. OpenVINO can also
  use Intel iGPUs and NPUs once Intel's GPU/NPU drivers are installed.

## Quick demo (no game files needed)

```bash
python -m clashcv demo
```

The first run draws fake sprites and cards and generates a synthetic dataset.
It fine-tunes YOLOv8n (about 6 minutes on a laptop CPU, faster on a GPU),
renders an animated phone-screen video, then runs the full pipeline in a
window. Press `q` to quit. Everything is cached in `runs/demo/`, so later runs
start immediately. Use `--rebuild` to start over. Without a display, it writes
`runs/demo/demo_overlay.mp4` instead.

## Labelled video (KataCR-style overlay)

```bash
python -m clashcv annotate match.mp4 labelled.mp4 --weights best.pt --cards weights/cards.pt
python -m clashcv annotate match.mp4 labelled.mp4 --weights best.pt --cards weights/cards.pt --layout panels
```

- **Units:** boxes in a colour per class, labelled `<class><side> <track-id> <conf>`,
  e.g. `knight0 4 0.97`. Side 0 is ally and 1 is enemy, as in KataCR.
- **Hand cards:** each slot is boxed with the card name on top and
  `<cost>e <confidence>` underneath. Green means you can afford it, red means
  you can't. The next card is boxed as well.
- **HUD:** Reward, Frame, Time and Elixir, plus a `PLAY <card> @ (x,y)` callout
  whenever you deploy a card.
- **`--layout panels`:** KataCR's eval view. The raw screen, the labelled
  screen and the 18×32 state grid sit side by side, and the tile of each played
  card is highlighted.

`run` takes the same `--layout` and `--height` options for live viewing
(`--show`).

## Workflow

No game art ships with this repo. Record your own gameplay and build the assets
from it.

**1. Capture.** Record matches (`scrcpy --record match.mp4`). For live input,
mirror into v4l2 the way KataCR does:
```bash
sudo modprobe v4l2loopback
scrcpy --v4l2-sink=/dev/video2 --no-video-playback --max-fps 30
```

**2. Screen regions (usually automatic).** `run` and `annotate` find the layout
themselves: the elixir bar locates the hand and next card, and the princess
towers locate the tile grid, tower HP bars and arena crop. This takes a few
frames once the match is on screen and prints `screen layout calibrated`. Only
the timer box still comes from a preset. Passing `--config` or
`--no-auto-calibrate` turns it off. To set regions by hand, take one
screenshot and check the overlay:
```bash
python -m clashcv calibrate shot.png --out calib.png --dump my_screen.yaml
# edit my_screen.yaml until the boxes/grid line up, then pass --config my_screen.yaml everywhere
```

**3. Build the sprite library (the key KataCR idea).**
```bash
python -m clashcv extract-frames match.mp4 frames/ --every 30 --arena
# label a few hundred arena frames in CVAT/Label Studio/Roboflow (YOLO format)
python -m clashcv extract-segments frames/ labels/ assets/segments --names classes.txt
# review assets/segments/<class>/*.png and delete bad cut-outs
# put a few frames with an empty arena in assets/backgrounds/ (also arena crops)
```

**4. Generate a synthetic dataset and train the detector.**
```bash
python -m clashcv generate --n-train 20000 --n-val 1000 --out data/synth
python -m clashcv train-det data/synth/data.yaml --model yolov8s.pt --epochs 100
```
Sprites are drawn back to front by foot position, so occlusion looks like the
game's. Objects that are mostly hidden are left out of the labels. Mixing in
your hand-labelled real frames will help. For many classes, train several
specialised models and pass them all with `--weights a.pt b.pt` (combo).

**4b. Fix the model's mistakes and retrain (recommended).** Your recording plays
in the browser with the model's labels moving along with the troops. When one is
wrong, click the troop, type what it really is and press Enter: the fix covers
that troop for as long as it's on screen, and the video carries on.
```bash
python -m clashcv review match1.mp4 match2.mp4 --weights weights/best.pt   # label once, open the page
python -m clashcv review                                                  # continue later
python -m clashcv review-build --base data/cr                             # what you watched + original data
python -m clashcv train-det review/data.yaml --model weights/best.pt --epochs 40 --device 0
python -m clashcv review-score weights/best.pt runs/detect/clash/weights/best.pt   # old vs new
```
- **What you play counts as checked** and is trained on (one frame a second, two
  around your fixes). So pause and fix what you see, or press "Too messy" to
  leave a bit out.
- **No label on a troop:** drag a box around it and type its name. The box follows
  it, but drifts within a second or two. Draw it again where the troop is now and
  press Enter; the path in between is filled in. Only parts near your boxes, or
  between two of them at most 2.5 s apart, are trained on.
- **Dashed yellow labels** are guesses. Unanswered ones are greyed out in training.
- Only switch to the new weights if `review-score` says they're better. It scores
  on a whole match kept out of training, so review at least two. Always pass
  `--base`, or training forgets the other troops. New names need about 30+ examples.
- Expect about 2.5 MB of disk per second of match in `review/`.

**5. Card classifier.**
```bash
python -m clashcv extract-cards match.mp4 data/cards_raw --every 15
# sort crops into data/cards/<card-name>/ (include an "empty" class)
python -m clashcv train-cls data/cards --out weights/cards.pt
```
To recognise **every** card (not just the ones you've recorded), synthesise
hand crops from card art (`assets/card_art/<card>.png`, RGBA) and merge your
real crops in:
```bash
python -m clashcv synth-cards --art assets/card_art --real data/cards --out data/cards_full
python -m clashcv train-cls data/cards_full --out weights/cards.pt --epochs 10 --batch 64
```
To skip training, pass `--cards templates/`, a folder holding one
`<card-name>.png` per card.

**6. Run.** Export your detector for speed first (see [Speed](#speed-live-play)).
```bash
python -m clashcv export-det runs/detect/clash/weights/best.pt --data data/synth/data.yaml
python -m clashcv run /dev/video2 --weights runs/detect/clash/weights/best_int8_openvino_model \
    --cards weights/cards.pt --config my_screen.yaml --show
# --save out.mp4 writes an overlay video; --ocr reads the clock
# --play [--dry-run] lets the rule agent play through adb
```

**7. (Optional) Learned policy, offline, like KataCR.**
```bash
python -m clashcv build-episode replay1.mp4 eps/ep1.npz --weights best.pt --cards weights/cards.pt --classes data/synth/classes.json
python -m clashcv train-policy eps/ --classes data/synth/classes.json
```

## Design notes

- **Ally vs enemy.** KataCR adds a "belong" head to YOLO. Here the team comes
  from the colour of the HP bar or level badge above each box (blue or red).
  If no bar is visible, the unit's half of the arena decides. So one class per
  unit type is enough.
- **Elixir and tower HP** are read from bar fill (rightmost filled column),
  not OCR. Elixir jumps must persist for a moment to count. Tower HP is `None`
  while hidden and 0 once the tower is destroyed, which is decided from the
  detected towers, because red ground looks like a full enemy bar.
- **Tracking.** Boxes are matched to where each track should be by now, class and
  side are voted over the track, and a unit is reported from its 3rd frame.
- **Action detection.** A played card leaves its slot empty for about a second
  and a *different* card replaces it; a cancelled drag brings the same card
  back. The elixir drop then gives the time and the new unit (or, for flying
  spells, the "-cost" popup) gives the tile. Plays are reported 1-3 s late, with
  `frame_idx` set to the actual play. `units_for_card` in `constants.py` maps
  cards to the units they spawn.
- **Coordinates.** Everything is in relative screen boxes and an 18×32 tile
  grid. `calibration.py` holds the reference geometry. Pass `t=` (seconds) to
  `Perceiver.step` for live sources, or set `Perceiver.fps` for recordings.

Use this for research and offline analysis. Automating play in live ladder
matches is against Supercell's Terms of Service. Use friendly battles or
training camp.

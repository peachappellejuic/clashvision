"""`python -m clashcv <command>` - see README for the full workflow."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import ScreenConfig


def _cfg(a) -> ScreenConfig:
    return ScreenConfig.load(getattr(a, "config", None))


def _auto_calibrate(a) -> bool:
    """On unless the user supplied a layout or turned it off."""
    return not a.config and not a.no_auto_calibrate


def cmd_calibrate(a):
    import cv2
    cfg = _cfg(a)
    img = cv2.imread(a.frame)
    if img is None:
        raise SystemExit(f"cannot read {a.frame}")
    from .visualize import draw_regions

    cv2.imwrite(a.out, draw_regions(img, cfg))
    print(f"wrote overlay to {a.out}  (frame {img.shape[1]}x{img.shape[0]})")
    if a.dump:
        cfg.save(a.dump)
        print(f"wrote editable config to {a.dump}")


def cmd_extract_frames(a):
    import cv2
    from .capture import VideoSource
    from .regions import crop

    cfg, out = _cfg(a), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, f in enumerate(VideoSource(a.video, stride=a.every)):
        cv2.imwrite(str(out / f"{Path(a.video).stem}_{i:06d}.jpg"), crop(f, cfg.arena) if a.arena else f)
        n += 1
    print(f"saved {n} frames to {out}")


def cmd_extract_cards(a):
    """Dump hand-card crops for labelling into data/cards/<name>/."""
    import cv2
    from .capture import VideoSource
    from .regions import crop

    cfg, out = _cfg(a), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, f in enumerate(VideoSource(a.video, stride=a.every)):
        for s, b in enumerate(cfg.cards):
            cv2.imwrite(str(out / f"{i:06d}_s{s}.png"), crop(f, b))
            n += 1
    print(f"saved {n} card crops to {out} - sort them into {out}/<card-name>/ folders")


def cmd_extract_segments(a):
    from .generation import extract_segments

    names = [l.strip() for l in Path(a.names).read_text().splitlines() if l.strip()]
    print(f"extracted {extract_segments(a.images, a.labels, names, a.out)} segments into {a.out}")


def cmd_generate(a):
    from .constants import DETECTION_CLASSES
    from .generation import SyntheticGenerator, load_backgrounds, load_segments

    segs = load_segments(a.segments)
    names = sorted(segs) if a.names == "auto" else (
        DETECTION_CLASSES if a.names == "default" else json.loads(Path(a.names).read_text()))
    missing = set(segs) - set(names)
    if missing:
        raise SystemExit(f"segment classes not in class list: {sorted(missing)}")
    gen = SyntheticGenerator(segs, load_backgrounds(a.backgrounds), names, size=(a.width, a.height),
                             sprite_scale=a.scale, units_range=(a.min_units, a.max_units), seed=a.seed)
    y = gen.write_dataset(a.out, a.n_train, a.n_val)
    print(f"dataset written: {y}")


def cmd_prepare_katacr(a):
    from .katacr_data import prepare

    prepare(a.dataset, a.out, n_synth=a.n_synth, n_synth_val=a.n_synth_val)


def cmd_train_det(a):
    from ultralytics import YOLO

    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project=a.project, name=a.name, plots=False,
                # Clash sprites have a meaningful orientation & colour (team!) - keep aug mild.
                fliplr=0.5, flipud=0.0, hsv_h=0.0, hsv_s=0.3, hsv_v=0.3, mosaic=0.5, degrees=0.0)


def cmd_synth_cards(a):
    from .classification.synth_cards import generate

    classes = generate(a.art, a.out, per_class=a.per_class, real_dir=a.real, seed=a.seed)
    print(f"wrote {len(classes)} classes to {a.out}")


def cmd_train_cls(a):
    from .classification import train_resnet

    acc = train_resnet(a.data, a.out, epochs=a.epochs, batch=a.batch, device=a.device,
                       pretrained=not a.no_pretrained)
    print(f"saved {a.out}  (val acc {acc:.3f})")


def _perceiver(a, cfg):
    from .perception import Perceiver, TimerOCR

    det = None
    if a.weights:
        from .detection import ComboDetector

        det = ComboDetector.from_weights(a.weights, cfg, conf=a.conf, imgsz=a.imgsz, device=a.device)
    cards = None
    if a.cards:
        from .classification import ResNetCardClassifier, TemplateCardClassifier

        cards = TemplateCardClassifier(a.cards) if Path(a.cards).is_dir() else ResNetCardClassifier(a.cards)
    return Perceiver(cfg, det, cards, ocr=TimerOCR() if a.ocr else None,
                     auto_calibrate=_auto_calibrate(a))


def _source_fps(spec: str) -> float:
    if Path(spec).is_dir():
        return 30.0
    import cv2

    cap = cv2.VideoCapture(spec)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if 1 <= fps <= 240 else 30.0


def _auto_crop(frame):
    from .regions import find_screen

    box = find_screen(frame)
    if box is None and frame.shape[1] > frame.shape[0]:
        print("warning: landscape video without black bars - pass --crop x,y,w,h for the phone screen")
    return box


def cmd_run(a):
    import cv2
    from .capture import is_live, open_source
    from .visualize import Renderer

    cfg = _cfg(a)
    per = _perceiver(a, cfg)
    renderer = Renderer(cfg, height=a.height, layout=a.layout)
    agent = ctrl = None
    if a.play:
        from .policy import AdbController, RuleAgent

        agent = RuleAgent()
    writer = None
    live = is_live(a.source)
    if not live:  # recordings run on their own clock, live sources on the wall clock
        per.fps = _source_fps(a.source) / max(1, a.stride)
    announced = per.calibrated
    t0, n = time.time(), 0
    crop_box = tuple(map(int, a.crop.split(","))) if getattr(a, "crop", None) else None
    for frame in open_source(a.source, a.stride, latest=False if getattr(a, "all_frames", False) else None):
        if n == 0:
            crop_box = crop_box or _auto_crop(frame)
            if crop_box:
                print(f"cropping to phone screen x,y,w,h = {','.join(map(str, crop_box))}")
        if crop_box:
            x, y, w, h = crop_box
            frame = frame[y:y + h, x:x + w]
        if n == 0 and not a.config:
            ratio = cfg.apply_aspect(frame.shape[1], frame.shape[0])
            print(f"screen {frame.shape[1]}x{frame.shape[0]} (h/w {frame.shape[0] / frame.shape[1]:.2f})"
                  f" -> using {ratio} layout preset; pass --config to override")
        st, actions, r = per.step(frame, t=time.time() - t0 if live else None)
        if per.calibrated and not announced:
            print(f"[{st.frame_idx}] screen layout calibrated from the elixir bar and towers")
            announced = True
        for act in actions:
            print(f"[{st.frame_idx}] played {act.card} (slot {act.slot}) at tile {act.tile}")
        if agent and per.calibrated:  # never tap through a guessed layout
            if ctrl is None:
                from .policy import AdbController

                ctrl = AdbController(cfg, frame.shape[1], frame.shape[0], a.serial, dry_run=a.dry_run)
            if (move := agent.act(st)) is not None:
                print(f"[{st.frame_idx}] agent: slot {move[0]} ({st.hand[move[0]]}) -> tile {move[1]}")
                ctrl.play(*move)
        if a.show or a.save:
            vis = renderer.render(frame, st, actions, r)
            if a.save:
                if writer is None:
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), a.fps,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if a.show:
                cv2.imshow("clashcv", vis if a.view_scale == 1 else
                           cv2.resize(vis, None, fx=a.view_scale, fy=a.view_scale))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        n += 1
        if n % 30 == 0:
            print(f"{n} frames  {n / (time.time() - t0):.1f} fps  elixir {st.elixir:.1f}  "
                  f"units {len(st.units)}  hand {st.hand}")
    if not per.calibrated:
        print("warning: couldn't calibrate the screen layout (elixir bar or towers not found), so elixir, "
              "cards and HP may be wrong - run `calibrate` and pass --config")
    if writer:
        writer.release()
        print(f"saved labelled video to {a.save}")


def cmd_annotate(a):
    """Video in -> labelled video out (same as `run --save`, with the source's fps)."""
    import cv2
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    a.source, a.save, a.fps = a.video, a.out, fps / max(1, a.stride)
    a.play = a.dry_run = False
    a.serial = None
    cmd_run(a)


def cmd_build_episode(a):
    from .capture import VideoSource
    from .constants import DETECTION_CLASSES
    from .policy.offline import build_episode

    cfg = _cfg(a)
    names = json.loads(Path(a.classes).read_text()) if a.classes else DETECTION_CLASSES
    per = _perceiver(a, cfg)
    per.fps = _source_fps(a.video) / max(1, a.stride)
    n = build_episode(VideoSource(a.video, a.stride), per, names, a.out)
    print(f"wrote {n} steps to {a.out}")


def cmd_train_policy(a):
    from .constants import DETECTION_CLASSES
    from .policy.offline import train_dt

    n = len(json.loads(Path(a.classes).read_text())) if a.classes else len(DETECTION_CLASSES)
    train_dt(a.episodes, n, a.out, steps=a.steps, batch=a.batch, context=a.context, device=a.device)
    print(f"saved {a.out}")


def cmd_export_det(a):
    from .detection.detector import arena_imgsz, export_openvino

    cfg = _cfg(a)
    imgsz = tuple(map(int, a.imgsz.split(","))) if a.imgsz else arena_imgsz(cfg)
    out = export_openvino(a.weights, cfg, int8=not a.fp16, data=a.data, fraction=a.fraction, imgsz=imgsz)
    print(f"exported {out}  (input {imgsz[0]}x{imgsz[1]})  - use it with --weights {out}")


def cmd_download_weights(a):
    from .weights import download, import_weights

    if a.from_dir is not None:
        return import_weights(a.from_dir, a.out, force=a.force)
    download(a.out, force=a.force)


def cmd_review(a):
    from .review.server import serve
    from .review.store import ReviewStore

    store = ReviewStore(a.dir)
    if a.videos:
        from .detection import ComboDetector
        from .review.select import LOW, select_frames

        if not a.weights:
            raise SystemExit("pass --weights, the detector that should pre-label the frames")
        for v in a.videos:
            cap_frame = _first_frame(v)
            crop = tuple(map(int, a.crop.split(","))) if a.crop else _auto_crop(cap_frame)
            w, h = (crop[2], crop[3]) if crop else (cap_frame.shape[1], cap_frame.shape[0])
            cfg = _cfg(a)
            if not a.config:
                cfg.apply_aspect(w, h)
            det = ComboDetector.from_weights([a.weights], cfg, conf=LOW, device=a.device)
            store.set_names([det.detectors[0].names[k] for k in sorted(det.detectors[0].names)])
            print(f"scanning {v} for frames worth reviewing")
            n = select_frames(v, det, cfg, store, n=a.frames, crop=crop, auto_calibrate=not a.config)
            print(f"queued {n} frames")
    if not store.ids():
        raise SystemExit(f"nothing to review in {a.dir} - pass a recording: review match.mp4 --weights best.pt")
    if not a.no_serve:
        serve(store, a.port, open_browser=not a.no_browser)


def _first_frame(video: str):
    """A frame from the middle: recordings often start on a black or loading screen."""
    import cv2

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read {video}")
    return f


def cmd_review_build(a):
    from .review import build

    y = build(a.dir, a.base, a.holdout, a.repeat)
    print(f"wrote {y}\ntrain with: python -m clashcv train-det {y} --model <your best.pt> --epochs 40 --device 0")


def cmd_review_score(a):
    from .review import score

    score(a.dir, a.weights, a.holdout, a.all, a.conf, a.device)


def cmd_demo(a):
    import os
    import sys

    from .demo import build

    p = build(a.out, epochs=a.epochs, device=a.device, rebuild=a.rebuild)
    show = not a.no_show and (sys.platform != "linux" or os.environ.get("DISPLAY")
                              or os.environ.get("WAYLAND_DISPLAY"))
    save = str(Path(a.out) / "demo_labelled.mp4")
    args = ["run", str(p["video"]), "--weights", str(p["weights"]), "--cards", str(p["cards"]),
            "--layout", a.layout, "--save", save]
    if a.device:
        args += ["--device", a.device]
    if show:
        args += ["--show"]
    print("[demo] running perception" + (" - press q in the window to quit" if show else ""))
    main(args)


def main(argv=None):
    p = argparse.ArgumentParser(prog="clashcv", description="Clash Royale computer vision toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help):
        s = sub.add_parser(name, help=help)
        s.set_defaults(fn=fn)
        s.add_argument("--config", help="ScreenConfig YAML override")
        return s

    def perception_args(s):
        s.add_argument("--weights", nargs="*", default=[], help="one or more YOLO .pt (combo)")
        s.add_argument("--cards", help="ResNet .pt checkpoint or a folder of card templates")
        s.add_argument("--ocr", action="store_true", help="read the timer with OCR")
        s.add_argument("--conf", type=float, default=0.35)
        s.add_argument("--imgsz", type=int, default=640)
        s.add_argument("--device", default=None)
        s.add_argument("--no-auto-calibrate", action="store_true",
                       help="use the aspect-ratio preset as is (auto-calibration is also off with --config)")
        s.add_argument("--stride", type=int, default=1, help="use every Nth frame")
        s.add_argument("--crop", help="x,y,w,h of the phone screen inside the video (default: auto)")

    s = add("calibrate", cmd_calibrate, "draw screen regions/grid on a screenshot")
    s.add_argument("frame"); s.add_argument("--out", default="calibration.png")
    s.add_argument("--dump", help="also write the current config as YAML for editing")

    s = add("extract-frames", cmd_extract_frames, "dump frames (or arena crops) from a video")
    s.add_argument("video"); s.add_argument("out"); s.add_argument("--every", type=int, default=30)
    s.add_argument("--arena", action="store_true", help="save only the arena crop")

    s = add("extract-cards", cmd_extract_cards, "dump hand-card crops for classifier labelling")
    s.add_argument("video"); s.add_argument("out"); s.add_argument("--every", type=int, default=30)

    s = add("extract-segments", cmd_extract_segments, "GrabCut sprites from YOLO-labelled frames")
    s.add_argument("images"); s.add_argument("labels"); s.add_argument("out")
    s.add_argument("--names", required=True, help="text file, one class name per line (label order)")

    s = add("generate", cmd_generate, "synthesise a YOLO dataset from sprites + backgrounds")
    s.add_argument("--segments", default="assets/segments")
    s.add_argument("--backgrounds", default="assets/backgrounds")
    s.add_argument("--out", default="data/synth")
    s.add_argument("--names", default="auto", help="'auto' (segment folders), 'default', or JSON list file")
    s.add_argument("--n-train", type=int, default=5000); s.add_argument("--n-val", type=int, default=500)
    s.add_argument("--width", type=int, default=576); s.add_argument("--height", type=int, default=896)
    s.add_argument("--scale", type=float, default=1.0, help="sprite scale vs. background")
    s.add_argument("--min-units", type=int, default=4); s.add_argument("--max-units", type=int, default=25)
    s.add_argument("--seed", type=int, default=None)

    s = add("prepare-katacr", cmd_prepare_katacr, "build a YOLO dataset from KataCR's public dataset")
    s.add_argument("dataset", help="clone of github.com/wty-yy/Clash-Royale-Detection-Dataset")
    s.add_argument("--out", default="data/cr")
    s.add_argument("--n-synth", type=int, default=4000, help="synthetic training images to add")
    s.add_argument("--n-synth-val", type=int, default=200)

    s = add("train-det", cmd_train_det, "train a YOLOv8 detector")
    s.add_argument("data"); s.add_argument("--model", default="yolov8s.pt")
    s.add_argument("--epochs", type=int, default=100); s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--batch", type=int, default=16); s.add_argument("--device", default=None)
    s.add_argument("--project", default="runs/detect"); s.add_argument("--name", default="clash")

    s = add("synth-cards", cmd_synth_cards, "synthesise hand-card crops for every card from card art")
    s.add_argument("--art", default="assets/card_art", help="folder of <card>.png RGBA card art")
    s.add_argument("--out", default="data/cards_full")
    s.add_argument("--real", default="data/cards", help="ImageFolder of real crops to merge in ('' = none)")
    s.add_argument("--per-class", type=int, default=60); s.add_argument("--seed", type=int, default=0)

    s = add("train-cls", cmd_train_cls, "train the ResNet hand-card classifier")
    s.add_argument("data"); s.add_argument("--out", default="weights/cards.pt")
    s.add_argument("--epochs", type=int, default=15); s.add_argument("--batch", type=int, default=32)
    s.add_argument("--device", default="cpu"); s.add_argument("--no-pretrained", action="store_true")

    s = add("run", cmd_run, "run perception (and optionally the agent) on a source")
    s.add_argument("source", help="video, folder, /dev/videoN, camera idx, adb[:serial], screen:x,y,w,h")
    perception_args(s)
    s.add_argument("--show", action="store_true"); s.add_argument("--save", help="write overlay mp4")
    s.add_argument("--fps", type=float, default=30); s.add_argument("--view-scale", type=float, default=1.0)
    s.add_argument("--layout", choices=["overlay", "panels"], default="overlay",
                   help="panels = KataCR eval view: raw | labelled | state grid")
    s.add_argument("--height", type=int, default=960, help="output height in pixels")
    s.add_argument("--all-frames", action="store_true",
                   help="process every frame of a live source instead of skipping to the newest")
    s.add_argument("--play", action="store_true", help="let the rule agent play via adb")
    s.add_argument("--dry-run", action="store_true", help="agent decides but doesn't tap")
    s.add_argument("--serial")

    s = add("annotate", cmd_annotate, "label a recorded match: boxes, card names, elixir -> new mp4")
    s.add_argument("video"); s.add_argument("out", nargs="?", default="annotated.mp4")
    perception_args(s)
    s.add_argument("--layout", choices=["overlay", "panels"], default="overlay")
    s.add_argument("--height", type=int, default=960)
    s.add_argument("--show", action="store_true", help="also preview while rendering")
    s.add_argument("--view-scale", type=float, default=1.0)

    s = add("build-episode", cmd_build_episode, "replay video -> offline SAR episode (.npz)")
    s.add_argument("video"); s.add_argument("out"); perception_args(s)
    s.add_argument("--classes", help="JSON class list (classes.json from generate)")

    s = add("train-policy", cmd_train_policy, "train the Decision Transformer on episodes")
    s.add_argument("episodes"); s.add_argument("--out", default="weights/policy.pt")
    s.add_argument("--classes"); s.add_argument("--steps", type=int, default=2000)
    s.add_argument("--batch", type=int, default=16); s.add_argument("--context", type=int, default=30)
    s.add_argument("--device", default="cpu")

    s = add("export-det", cmd_export_det, "export the detector to OpenVINO (INT8/FP16) for ~3x faster CPU inference")
    s.add_argument("weights", help="YOLO .pt")
    s.add_argument("--data", help="data.yaml to calibrate INT8 on (e.g. data/cr/data.yaml)")
    s.add_argument("--fp16", action="store_true", help="FP16 instead of INT8 (no data needed, ~1.4x)")
    s.add_argument("--fraction", type=float, default=0.05, help="share of the train set used for calibration")
    s.add_argument("--imgsz", help="h,w network input (default: matches the arena crop)")

    s = add("download-weights", cmd_download_weights, "download the pretrained detector + card classifier")
    s.add_argument("--from-dir", type=Path, help="verify and import best.pt and cards.pt offline")
    s.add_argument("--out", default="weights"); s.add_argument("--force", action="store_true")

    s = add("review", cmd_review, "check and fix the model's labels in your browser, to train on")
    s.add_argument("videos", nargs="*", help="recordings to pick frames from (none = continue reviewing)")
    s.add_argument("--dir", default="review", help="folder holding the review queue and your labels")
    s.add_argument("--weights", help="detector that pre-labels the frames")
    s.add_argument("--frames", type=int, default=60, help="frames to queue per recording")
    s.add_argument("--crop", help="x,y,w,h of the phone screen inside the video (default: auto)")
    s.add_argument("--device", default=None); s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    s.add_argument("--no-serve", action="store_true", help="only queue frames")

    s = add("review-build", cmd_review_build, "turn reviewed frames into a training set")
    s.add_argument("--dir", default="review")
    s.add_argument("--base", help="original training set to mix in, e.g. data/cr (keeps old troops from being forgotten)")
    s.add_argument("--holdout", nargs="*", help="recording names kept out of training, for review-score")
    s.add_argument("--repeat", type=int, default=5, help="times each reviewed frame is shown per epoch")

    s = add("review-score", cmd_review_score, "compare detectors on your reviewed frames")
    s.add_argument("weights", nargs="+"); s.add_argument("--dir", default="review")
    s.add_argument("--holdout", nargs="*"); s.add_argument("--conf", type=float, default=0.35)
    s.add_argument("--all", action="store_true", help="also score on frames used for training")
    s.add_argument("--device", default=None)

    s = add("demo", cmd_demo, "self-contained demo: builds fake assets, trains, and runs (no game files needed)")
    s.add_argument("--out", default="runs/demo", help="cache folder (reused on later runs)")
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--device", default=None, help="e.g. cpu, 0 (GPU), mps")
    s.add_argument("--rebuild", action="store_true", help="delete the cache and rebuild")
    s.add_argument("--no-show", action="store_true", help="don't open a window (video is still saved)")
    s.add_argument("--layout", choices=["overlay", "panels"], default="panels")

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()

"""Turn reviewed frames into a training set, and score detectors against them."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..detection.tracker import _UI
from ..detection.types import iou_matrix
from .clip import export_all
from .store import ReviewStore, full_name


def final_boxes(ann: dict) -> list[dict]:
    """Boxes to train on: unaccepted suggestions don't count."""
    return [b for b in ann["boxes"] if not b["maybe"]]


def split(store: ReviewStore, holdout: list[str] | None = None) -> tuple[list, list, str]:
    """(train, held-out, description). Whole videos are held out when there are several,
    because neighbouring frames of one match are nearly identical."""
    done = store.frames("done")
    videos = sorted({a["video"] for _, a in done})
    if holdout:
        if unknown := set(holdout) - set(videos):
            raise SystemExit(f"no reviewed frames for {sorted(unknown)}; reviewed videos: {videos}")
        held = set(holdout)
    elif len(videos) > 1:
        held = {min(videos, key=lambda v: sum(a["video"] == v for _, a in done))}
    else:
        done.sort(key=lambda x: x[1]["frame"])
        k = len(done) - max(1, len(done) // 5) if len(done) > 1 else len(done)
        return done[:k], done[k:], "the end of the only reviewed match (review a second match for a fair test)"
    return ([x for x in done if x[1]["video"] not in held], [x for x in done if x[1]["video"] in held],
            f"held-out match: {', '.join(sorted(held))}")


def build(root: str | Path, base: str | Path | None = None, holdout: list[str] | None = None,
          repeat: int = 5) -> Path:
    """Write YOLO labels and a data.yaml that mixes reviewed frames into the base dataset."""
    import yaml

    store = ReviewStore(root)
    export_all(store)
    train, val, how = split(store, holdout)
    if not train:
        raise SystemExit("no reviewed frames to train on yet - run `review` first")
    names = store.names()
    used = Counter(full_name(b["cls"], b["side"]) for _, a in train + val for b in final_boxes(a))
    new = sorted(set(used) - set(names))
    names = names + new  # appended, so the base dataset's class ids stay valid
    ids = {n: i for i, n in enumerate(names)}
    top = store.root.resolve()

    train_src, val_src = [], []
    if base:
        base = Path(base).resolve()
        cfg = yaml.safe_load((base / "data.yaml").read_text())
        have = [cfg["names"][k] for k in sorted(cfg["names"])] if isinstance(cfg["names"], dict) else cfg["names"]
        if have != store.names():
            raise SystemExit(f"{base} has different classes from the detector used for reviewing")
        train_src, val_src = [str(base / "images" / "train")], [str(base / "images" / "val")]

    for fid, a in train + val:
        p = top / "labels" / f"{fid}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for b in final_boxes(a):
            x0, y0, x1, y1 = b["xyxy"]
            lines.append(f"{ids[full_name(b['cls'], b['side'])]} {(x0 + x1) / 2 / a['w']:.6f} {(y0 + y1) / 2 / a['h']:.6f} "
                         f"{(x1 - x0) / a['w']:.6f} {(y1 - y0) / a['h']:.6f}\n")
        p.write_text("".join(lines))
    for part, items, k in (("train", train, repeat), ("val", val, 1)):
        (top / f"{part}.txt").write_text("".join(f"{top / 'images' / fid}.jpg\n" for fid, _ in items) * k)
    out = top / "data.yaml"
    out.write_text(yaml.safe_dump(dict(
        path=str(top), train=[*train_src, str(top / "train.txt")],
        val=[*val_src, *([str(top / "val.txt")] if val else [])] or [str(top / "train.txt")],
        names=dict(enumerate(names))), sort_keys=False))
    print(f"{len(train)} reviewed frames for training (x{repeat}), {len(val)} held out - {how}")
    if new:
        print("new classes: " + ", ".join(f"{n} ({used[n]} boxes)" for n in new))
    if thin := [n for n in new if used[n] < 30]:
        print(f"warning: under 30 examples of {', '.join(thin)} - expect weak results until you label more")
    if not base:
        print("warning: no --base dataset, so training will forget troops that aren't in your reviewed frames")
    return out


def match(pred, truth, iou: float = 0.5) -> tuple[Counter, Counter, Counter, Counter]:
    """(correct, extra, missed, confused) counts by class name. `pred`: [(name, conf, xyxy)]."""
    tp, fp, fn, mix = Counter(), Counter(), Counter(), Counter()
    ious = iou_matrix(np.array([p[2] for p in pred], float).reshape(-1, 4),
                      np.array([t[1] for t in truth], float).reshape(-1, 4))
    free = set(range(len(truth)))
    left = []
    for i in sorted(range(len(pred)), key=lambda i: -pred[i][1]):
        j = max((j for j in free if truth[j][0] == pred[i][0] and ious[i, j] >= iou), key=lambda j: ious[i, j], default=None)
        if j is None:
            left.append(i)
        else:
            free.discard(j)
            tp[pred[i][0]] += 1
    for i in left:
        fp[pred[i][0]] += 1
        j = max((j for j in free if ious[i, j] >= iou), key=lambda j: ious[i, j], default=None)
        if j is not None:
            mix[truth[j][0], pred[i][0]] += 1
    for j in free:
        fn[truth[j][0]] += 1
    return tp, fp, fn, mix


def score(root: str | Path, weights: list[str], holdout: list[str] | None = None, everything: bool = False,
          conf: float = 0.35, device=None) -> dict[str, tuple[float, float]]:
    """Precision and recall on troops, spells and towers against your reviewed labels."""
    import cv2

    from ..detection.detector import YoloDetector

    store = ReviewStore(root)
    export_all(store)
    train, val, how = split(store, holdout)
    items = train + val if everything else val
    if not items:
        raise SystemExit("no reviewed frames to score on yet")
    print(f"scoring on {len(items)} reviewed frames - {'all of them, including training frames' if everything else how}")
    results = {}
    for w in weights:
        det = YoloDetector(w, conf=conf, device=device)
        tot = defaultdict(Counter)
        for fid, a in items:
            pred = [(full_name(d.cls, d.side), d.conf, d.xyxy) for d in det(cv2.imread(str(store.image_path(fid))))
                    if d.cls not in _UI]
            truth = [(full_name(b["cls"], b["side"]), b["xyxy"]) for b in final_boxes(a) if b["cls"] not in _UI]
            for k, c in zip(("tp", "fp", "fn", "mix"), match(pred, truth)):
                tot[k].update(c)
        tp, fp, fn = (sum(tot[k].values()) for k in ("tp", "fp", "fn"))
        p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
        results[w] = p, r
        print(f"\n{w}\n  labels that are right: {p:.1%}   troops found: {r:.1%}   ({tp} right, {fp} wrong/extra, {fn} missed)")
        if tot["fn"]:
            print("  most missed:   " + ", ".join(f"{n} {k}/{k + tot['tp'][n]}" for n, k in tot["fn"].most_common(6)))
        if tot["mix"]:
            print("  most confused: " + ", ".join(f"{t} -> {g} x{k}" for (t, g), k in tot["mix"].most_common(6)))
    return results

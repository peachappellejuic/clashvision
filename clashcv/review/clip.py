"""Review a recording as a playing video: one label per troop, not per frame.

`scan` runs the detector once and links its boxes into tracks. In the browser you watch
the match and only fix tracks that are wrong. Training frames are then cut from the parts
you watched.

    <root>/clips/<video>/play/<k>.jpg   small frames for playback (k counts played frames)
    <root>/clips/<video>/full/<k>.jpg   full-size frames that can become training images
    <root>/clips/<video>/scan.json      what the model saw; never changed afterwards
    <root>/clips/<video>/fixes.json     your edits, and which parts you watched

Boxes are fractions of the arena crop, so they fit both the small and the full-size image.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..calibration import AutoCalibrator
from ..constants import TOWER_CLASSES
from ..detection.tracker import _UI, IoUTracker
from ..detection.types import iou_matrix
from ..regions import to_pixels
from .store import NAME, UNKNOWN, ReviewStore

SURE = 0.35       # the pipeline's default confidence cut-off
LOW = 0.15        # weaker detections down to here are shown as guesses
PLAY_WIDTH = 600  # px; the training images keep the full size


def video_name(path: str | Path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(path).stem).strip("_") or "video"


def _iou(a, b) -> float:
    return float(iou_matrix(np.array([a], float), np.array([b], float))[0, 0])


def _covers(a, b) -> bool:
    """Most of `b` lies inside `a`, or they overlap a lot."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w > 0 and h > 0 and w * h > 0.6 * (b[2] - b[0]) * (b[3] - b[1]) or _iou(a, b) > 0.3


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


# -- scanning ---------------------------------------------------------------------------

def _orphan_bars(dets) -> list:
    """HP bars / level badges with no unit under them: probably a unit the model missed."""
    units = [d for d in dets if d.cls not in _UI and d.conf >= SURE]
    out = []
    for b in dets:
        if b.cls not in ("bar", "bar-level") or b.conf < 0.5:
            continue
        (cx, _), bottom = b.center, b.xyxy[3]
        if not any(u.xyxy[0] - 25 <= cx <= u.xyxy[2] + 25 and u.xyxy[1] - 60 <= bottom <= u.xyxy[3]
                   for u in units):
            out.append(b)
    return out


def _best(votes: dict):
    return max(votes, key=votes.get)


def link(seen: list[tuple], fps: float) -> list[dict]:
    """[(k, track id, cls, side, conf, box)] -> tracks with one label and a box for every frame."""
    by_id = defaultdict(list)
    for s in seen:
        by_id[s[1]].append(s)
    parts = []
    for rows in by_id.values():
        cls, side = defaultdict(float), defaultdict(float)
        for _, _, c, s, conf, _ in rows:
            cls[c] += conf
            side[s] += conf if s >= 0 else 1e-6
        parts.append(dict(cls=_best(cls), side=_best(side), votes=cls, rows=rows))

    # The live tracker gives up on a hidden troop after a moment; here we can look ahead.
    parts.sort(key=lambda p: p["rows"][0][0])
    joined: list[dict] = []
    for p in parts:
        k0, first, best = p["rows"][0][0], np.array(p["rows"][0][5]), None
        for q in joined:
            k1, last = q["rows"][-1][0], np.array(q["rows"][-1][5])
            if (q["cls"], q["side"]) != (p["cls"], p["side"]) or not 0 < k0 - k1 <= 1.5 * fps:
                continue
            size = max(*(last[2:] - last[:2]), 1e-6)
            far = np.abs((first[:2] + first[2:] - last[:2] - last[2:]) / 2).max() / size
            if far < 0.5 + (k0 - k1) / fps and (best is None or far < best[0]):
                best = far, q
        if best:
            q = best[1]
            q["rows"] += p["rows"]
            for c, v in p["votes"].items():
                q["votes"][c] += v
        else:
            joined.append(p)

    tracks = []
    for p in joined:
        rows = p["rows"]
        sure = sum(r[4] >= SURE for r in rows)
        if sure < 2 and len(rows) < 4:
            continue  # a flicker, gone before anyone could look at it
        share = p["votes"][p["cls"]] / sum(p["votes"].values())
        maybe = sure < 2 or p["cls"] == UNKNOWN
        why = ("HP bar with no troop" if p["cls"] == UNKNOWN else "weak guess" if maybe else
               "could also be " + _best({c: v for c, v in p["votes"].items() if c != p["cls"]})
               if share < 0.7 else "")
        ks = [r[0] for r in rows]
        at = np.arange(ks[0], ks[-1] + 1)
        cols = np.array([r[5] for r in rows], float).T
        boxes = np.stack([np.interp(at, ks, c) for c in cols], 1)
        tracks.append(dict(id=str(len(tracks) + 1), cls=p["cls"], side=p["side"], start=int(ks[0]),
                           maybe=maybe, why=why, by="model", boxes=boxes.round(4).tolist()))

    sure = [t for t in tracks if not t["maybe"]]

    def covered(t) -> bool:
        """A second opinion on a troop that already has a label."""
        n = 0
        for j, b in enumerate(t["boxes"], t["start"]):
            n += any(0 <= j - o["start"] < len(o["boxes"]) and _covers(o["boxes"][j - o["start"]], b) for o in sure)
        return n > 0.5 * len(t["boxes"])

    return [t for t in tracks if not t["maybe"] or not covered(t)]


def scan(video: str | Path, detector, cfg, store: ReviewStore, crop=None, auto_calibrate: bool = True,
         play_fps: float = 20.0, detect_every: int = 2, sample_s: float = 0.5, progress=print) -> str:
    """Prepare `video` for reviewing. `detector` must be built with conf=LOW."""
    name = video_name(video)
    out = store.root / "clips" / name
    if (out / "scan.json").exists():
        progress(f"{name} was already scanned; your fixes are kept")
        return name
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if 1 <= src_fps <= 240 else 30.0
    total, step = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max(1, round(src_fps / play_fps))
    fps = src_fps / step
    every = max(1, round(sample_s * fps / detect_every)) * detect_every
    part = out.with_name(f".{name}.part")  # renamed when finished, so an interrupted scan starts over
    shutil.rmtree(part, ignore_errors=True)
    for d in ("play", "full"):
        (part / d).mkdir(parents=True)

    cal, tracker, bars = AutoCalibrator(cfg) if auto_calibrate else None, IoUTracker(), IoUTracker()
    seen, samples, first, last, i, k, size = [], {}, None, -1, -1, 0, None
    while cap.grab():
        i += 1
        if i % step:
            continue
        looking = first is None or k % detect_every == 0
        if first is None and (i // step) % detect_every:
            continue  # menus and loading screens: only check whether the match has started
        ok, frame = cap.retrieve()
        if not ok:
            break
        if crop:
            frame = frame[crop[1]:crop[1] + crop[3], crop[0]:crop[0] + crop[2]]
        h, w = frame.shape[:2]
        dets = detector(frame) if looking else []
        if looking and cal:
            cal.update_grid(dets, w, h)
        if looking and sum(d.cls in TOWER_CLASSES and d.conf >= 0.6 for d in dets) >= 3 and (not cal or cal.grid_done):
            if first is None:
                first = i
            last = k
        if first is None:
            continue
        ax0, ay0, ax1, ay1 = to_pixels(cfg.arena, w, h)
        aw, ah = ax1 - ax0, ay1 - ay0
        arena = frame[ay0:ay1, ax0:ax1]
        size = size or (min(aw, PLAY_WIDTH), round(min(aw, PLAY_WIDTH) * ah / aw))  # one size, even if the crop moves
        cv2.imwrite(str(part / "play" / f"{k}.jpg"), cv2.resize(arena, size, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])

        def rel(q):
            q = [min(max((q[0] - ax0) / aw, 0), 1), min(max((q[1] - ay0) / ah, 0), 1),
                 min(max((q[2] - ax0) / aw, 0), 1), min(max((q[3] - ay0) / ah, 0), 1)]
            return q if q[2] - q[0] > 0.004 and q[3] - q[1] > 0.004 else None

        if looking:
            things = [d for d in dets if d.cls not in _UI]
            raw = [(d.cls, d.side, d.conf) for d in things]
            for (c, s, conf), d in zip(raw, tracker.update(things)):
                if q := rel(d.xyxy):
                    seen.append((k, d.track_id, c, s, conf, q))
            for b in bars.update(_orphan_bars(dets)):
                cx, bottom = b.center[0], b.xyxy[3]
                if q := rel((cx - 0.045 * aw, bottom, cx + 0.045 * aw, bottom + 0.065 * ah)):
                    seen.append((k, -b.track_id, UNKNOWN, b.side, 0.2, q))
            if last == k and k % every == 0:
                cv2.imwrite(str(part / "full" / f"{k}.jpg"), arena, [cv2.IMWRITE_JPEG_QUALITY, 95])
                samples[k] = dict(frame=i, w=aw, h=ah, ui=[
                    dict(cls=d.cls, side=d.side, conf=round(float(d.conf), 3), box=[round(float(v), 4) for v in q])
                    for d in dets if d.cls in _UI and d.conf >= SURE and (q := rel(d.xyxy))])
        k += 1
        if k % 500 == 0:
            progress(f"  {100 * i // max(total, 1)}% scanned")
    cap.release()
    if first is None:
        shutil.rmtree(part)
        raise SystemExit(f"no match footage found in {video} (couldn't see the princess towers)")
    for j in range(last + 1, k):  # the results screen
        (part / "play" / f"{j}.jpg").unlink()
    _write(part / "scan.json", dict(
        video=name, fps=fps, frames=last + 1, start_s=round(first / src_fps, 2), samples=samples,
        tracks=link([s for s in seen if s[0] <= last], fps)))
    part.rename(out)
    return name


# -- following a troop the model missed ---------------------------------------------------

def follow(frame_at, k: int, box: list[float], stop: int, step: int, taken=lambda k: ()) -> list[list[float]]:
    """Boxes for frames k+step, k+2*step, ... up to `stop` (excluded): sparse optical flow, given up
    when it stops being reliable or when the model's own label (`taken`) covers the troop."""
    prev = frame_at(k)
    if prev is None:
        return []
    h, w = prev.shape[:2]
    q, out = np.array(box) * (w, h, w, h), []
    covered = {i for i, b in taken(k) if _iou(b, box) > 0.4}
    for j in range(k + step, stop, step):
        cur = frame_at(j)
        if cur is None:
            break
        bw, bh = q[2:] - q[:2]
        gx, gy = np.meshgrid(np.linspace(0.2, 0.8, 7), np.linspace(0.15, 0.85, 8))
        p0 = np.stack([q[0] + gx.ravel() * bw, q[1] + gy.ravel() * bh], 1).astype(np.float32)[:, None]
        lk = dict(winSize=(17, 17), maxLevel=2)
        p1, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
        good = (ok1 & ok2).ravel().astype(bool) & (np.linalg.norm(back - p0, axis=2).ravel() < 1.5)
        if good.sum() < 10:
            break
        d = (p1 - p0)[good, 0]
        moving = np.linalg.norm(d, axis=1) > 0.4  # the ground inside the box stands still, the troop doesn't
        q = q + np.tile(np.median(d[moving] if moving.mean() > 0.3 else d, axis=0), 2)
        r = q / (w, h, w, h)
        if (r[:2] + r[2:]).min() < 0 or (r[:2] + r[2:]).max() > 2:
            break
        r = np.clip(r, 0, 1).round(4).tolist()
        if any(i not in covered and _iou(b, r) > 0.5 for i, b in taken(j)):
            break
        out.append(r)
        prev = cur
    return out


def path(frame_at, keys: dict[int, list[float]], first: int, last: int, far: int,
         taken=lambda k: ()) -> tuple[int, list]:
    """(start, boxes) through the hand-drawn boxes `keys`, followed up to `far` frames past both ends.
    In between, the drift is spread out so that the path really passes through each drawn box."""
    ks = sorted(keys)
    before = follow(frame_at, ks[0], keys[ks[0]], max(first - 1, ks[0] - far), -1, taken)
    boxes = [*before[::-1], list(keys[ks[0]])]
    for a, b in zip(ks, ks[1:]):
        n, end, start = b - a, np.array(keys[b]), np.array(keys[a])
        f = np.array(follow(frame_at, a, keys[a], b + 1, 1)) if n <= 2 * far else np.empty(0)
        share = np.arange(1, n + 1)[:, None] / n
        way = f + (end - f[-1]) * share if len(f) == n else start + (end - start) * share
        boxes += np.clip(way, 0, 1).round(4).tolist()
    boxes += follow(frame_at, ks[-1], keys[ks[-1]], min(last + 1, ks[-1] + far), 1, taken)
    return ks[0] - len(before), boxes


# -- a scanned recording and your fixes -----------------------------------------------------

def add_span(spans: list[list[int]], a: int, b: int) -> list[list[int]]:
    """Merge [a, b] into sorted, non-overlapping inclusive spans."""
    out = []
    for s, e in sorted([*spans, [a, b]]):
        if out and s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _inside(k: int, spans) -> bool:
    return any(a <= k <= b for a, b in spans)


class Clip:
    # Measured on a real match: a box followed for 0.25s / 2s is still right 82% / 43% of the time,
    # but 89% between two drawn boxes 2s apart. So following is only a suggestion.
    FOLLOW_S, ALONE_S, BETWEEN_S = 3.0, 0.25, 2.5

    def __init__(self, store: ReviewStore, name: str):
        if name not in clips(store):
            raise KeyError(name)
        self.store, self.name, self.dir = store, name, store.root / "clips" / name
        self.scan = json.loads((self.dir / "scan.json").read_text())
        p = self.dir / "fixes.json"
        self.fixes = json.loads(p.read_text()) if p.exists() else dict(watched=[], skip=[], edits=[])
        self.lock = threading.Lock()

    def frame_path(self, k: int) -> Path:
        return self.dir / "play" / f"{int(k)}.jpg"

    def _gray(self, k: int):
        return cv2.imread(str(self.frame_path(k)), cv2.IMREAD_GRAYSCALE)

    def tracks(self) -> dict[str, dict]:
        """The model's tracks with your edits applied, in the order you made them."""
        t = {x["id"]: dict(x) for x in self.scan["tracks"]}
        for e in self.fixes["edits"]:
            if e["op"] == "add":
                t[e["id"]] = dict(id=e["id"], cls=e["cls"], side=e["side"], start=e["start"], boxes=e["boxes"],
                                  keys=e["keys"], maybe=False, why="", by="human")
                continue
            if e["op"] == "move":
                if e["id"] in t:
                    t[e["id"]] = {**t[e["id"]], "start": e["start"], "boxes": e["boxes"], "keys": e["keys"]}
                continue
            for i in e["ids"]:
                x = t.get(i)
                if x is None:
                    continue
                if x["start"] < e.get("at", 0) < x["start"] + len(x["boxes"]):  # only from this moment on
                    n = e["at"] - x["start"]
                    t[i] = {**x, "boxes": x["boxes"][:n]}
                    x = {**x, "id": f"{i}@{e['at']}", "start": e["at"], "boxes": x["boxes"][n:]}
                if e["op"] == "remove":
                    t.pop(x["id"], None)
                else:
                    t[x["id"]] = {**x, "cls": e["cls"], "side": e["side"], "maybe": False, "why": "", "by": "human"}
        for x in t.values():
            if "keys" in x:
                x["trust"] = self._trust(x)
        return t

    def _trust(self, x: dict) -> list[list[int]]:
        """The frames where a hand-drawn track is close enough to what you drew to train on."""
        end = x["start"] + len(x["boxes"]) - 1
        ks = sorted(k for k in map(int, x["keys"]) if x["start"] <= k <= end)
        near, out = round(self.ALONE_S * self.scan["fps"]), []
        for k in ks:
            out = add_span(out, max(x["start"], k - near), min(end, k + near))
        for a, b in zip(ks, ks[1:]):
            if b - a <= self.BETWEEN_S * self.scan["fps"]:
                out = add_span(out, a, b)
        return out

    def edit(self, e: dict) -> None:
        """Apply one action from the page and save it straight away. Bad input raises ValueError."""
        n = self.scan["frames"]

        def frame(v) -> int:
            if not 0 <= int(v) < n:
                raise ValueError("that moment is outside the video")
            return int(v)

        with self.lock:
            f, op = json.loads(json.dumps(self.fixes)), e["op"]
            if op in ("name", "add"):
                label = dict(cls=str(e["cls"]), side=int(e["side"]))
                if not NAME.fullmatch(label["cls"]):
                    raise ValueError("use lower-case letters, numbers and dashes for the name")
                if label["side"] not in (-1, 0, 1):
                    raise ValueError("bad side")
            if op in ("name", "remove"):
                have, ids = self.tracks(), [str(i) for i in e["ids"]]
                if not ids or any(i not in have for i in ids):
                    raise ValueError("that label no longer exists")
                f["edits"].append(dict(op=op, ids=ids, **(label if op == "name" else {}),
                                       **({"at": frame(e["at"])} if e.get("at") is not None else {})))
            elif op in ("add", "move"):  # a troop the model missed: drawn, and drawn again where it drifted
                k, box = frame(e["at"]), [round(min(max(float(v), 0.0), 1.0), 4) for v in e["box"]]
                if len(box) != 4 or not (box[2] - box[0] > 0.01 and box[3] - box[1] > 0.005):
                    raise ValueError("box is too small")
                have = self.tracks()
                if op == "move":
                    old = have.get(str(e["id"]))
                    if old is None or "keys" not in old:
                        raise ValueError("that label no longer exists")
                    i, label, keys = old["id"], {}, {int(q): v for q, v in old["keys"].items()} | {k: box}
                else:
                    f["count"] = f.get("count", 0) + 1
                    i, keys = f"h{f['count']}", {k: box}
                there = [x for x in have.values() if not x["maybe"] and x["id"] != i]

                def taken(j):
                    return [(x["id"], x["boxes"][j - x["start"]]) for x in there
                            if 0 <= j - x["start"] < len(x["boxes"])]

                start, boxes = path(self._gray, keys, 0, n - 1, round(self.FOLLOW_S * self.scan["fps"]), taken)
                f["edits"].append(dict(op=op, id=i, **label, start=start, boxes=boxes, keys=keys))
            elif op == "undo":
                if f["edits"]:
                    f["edits"].pop()
            elif op in ("watched", "skip"):
                a, b = frame(e["from"]), frame(e["to"])
                f[op] = add_span(f[op], min(a, b), max(a, b))
            elif op == "unskip":
                k = frame(e["at"])
                f["skip"] = [s for s in f["skip"] if not s[0] <= k <= s[1]]
            else:
                raise ValueError(f"unknown action {op!r}")
            _write(self.dir / "fixes.json", f)
            self.fixes = f

    def training(self) -> list[tuple[int, dict, list[dict], list]]:
        """[(k, sample, labels, unanswered guesses)] from the parts you watched.

        Neighbouring frames teach the same thing, so it's one per second, or two while a troop
        you corrected is on screen.
        """
        tracks, out = list(self.tracks().values()), []
        for n, (k, s) in enumerate(sorted((int(k), s) for k, s in self.scan["samples"].items())):
            if not _inside(k, self.fixes["watched"]) or _inside(k, self.fixes["skip"]):
                continue
            here = [(x, x["boxes"][k - x["start"]]) for x in tracks if 0 <= k - x["start"] < len(x["boxes"])]
            if n % 2 and not any(x["by"] == "human" for x, _ in here):
                continue
            if any("trust" in x and not _inside(k, x["trust"]) for x, _ in here):
                continue  # there's a troop, but we can't say exactly where
            out.append((k, s, [dict(cls=x["cls"], side=x["side"], box=b, by=x["by"])
                               for x, b in here if not x["maybe"]] + [dict(u, by="model") for u in s["ui"]],
                        [b for x, b in here if x["maybe"]]))
        return out

    def state(self) -> dict:
        return dict(name=self.name, fps=self.scan["fps"], frames=self.scan["frames"], start_s=self.scan["start_s"],
                    tracks=list(self.tracks().values()), watched=self.fixes["watched"], skip=self.fixes["skip"],
                    edits=len(self.fixes["edits"]), ready=len(self.training()))

    def export(self) -> int:
        """Write the training frames into the store, replacing this clip's earlier export."""
        for fid, a in self.store.frames():
            if a["video"] == self.name and a.get("source") == "clip":
                self.store.remove(fid)
        frames = self.training()
        for k, s, labels, unanswered in frames:
            w, h = s["w"], s["h"]
            px = [[round(v * z, 1) for v, z in zip(b["box"], (w, h, w, h))] for b in labels]
            img = cv2.imread(str(self.dir / "full" / f"{k}.jpg"))
            if unanswered:
                # No label means "nothing here" to the trainer. We don't know that, so grey the spot out,
                # except where it touches a labelled troop.
                grey = np.zeros((h, w), bool)
                for on, bs in ((True, [np.array(b) * (w, h, w, h) for b in unanswered]), (False, px)):
                    for x0, y0, x1, y1 in bs:
                        grey[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = on
                img[grey] = 114
            fid = f"{self.name}.clip/{k:06d}"  # `<video>/` may hold older single-frame reviews
            p = self.store.image_path(fid)
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.store.write(fid, dict(
                video=self.name, frame=s["frame"], w=w, h=h, status="done", source="clip",
                boxes=[dict(cls=b["cls"], side=b["side"], xyxy=q, conf=b.get("conf", 1.0), maybe=False, by=b["by"])
                       for b, q in zip(labels, px) if q[2] - q[0] >= 3 and q[3] - q[1] >= 3]))
        return len(frames)


def clips(store: ReviewStore) -> list[str]:
    return sorted(p.parent.name for p in (store.root / "clips").glob("[!.]*/scan.json"))


def export_all(store: ReviewStore) -> None:
    for name in clips(store):
        print(f"{name}: {Clip(store, name).export()} training frames from the parts you watched")

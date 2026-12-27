import json
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest
import yaml

from clashcv.detection import Detection
from clashcv.review import Clip, ReviewStore, build, clip
from clashcv.review.dataset import match, split
from clashcv.review.clip import _orphan_bars, add_span, follow, link
from clashcv.review.server import make_server

NAMES = ["knight0", "knight1", "musketeer0", "bar0"]


def box(cls, side=0, track=-1, maybe=False, xyxy=(10, 10, 40, 50)):
    return dict(cls=cls, side=side, xyxy=list(xyxy), conf=0.5, track=track, maybe=maybe, by="model")


@pytest.fixture
def store(tmp_path):
    s = ReviewStore(tmp_path / "review")
    s.set_names(NAMES)
    for v, n in (("m1", 6), ("m2", 2)):
        for i in range(n):
            fid = f"{v}/{i:06d}"
            s.image_path(fid).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(s.image_path(fid)), np.zeros((200, 100, 3), np.uint8))
            b = [box("knight", track=7), box("knight", track=8), box("musketeer", maybe=True)]
            s.write(fid, dict(video=v, frame=i, t=float(i), w=100, h=200, status="todo", score=i, reasons=[],
                              boxes=b, model_boxes=b))
    return s


def set_label(store, fid, boxes, status="done"):
    store.write(fid, {**store.load(fid), "boxes": boxes, "status": status})


def test_build_mixes_datasets_and_appends_new_classes(store, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "data.yaml").write_text(yaml.safe_dump(dict(names=dict(enumerate(NAMES)))))
    for i in range(3):
        set_label(store, f"m1/{i:06d}", [box("knight", 1), box("rune-giant", 1), box("musketeer", maybe=True)], "done")
    set_label(store, "m2/000000", [box("knight")], "done")
    set_label(store, "m2/000001", [box("knight")], "skipped")
    d = yaml.safe_load(build(store.root, base, repeat=4).read_text())
    assert [d["names"][i] for i in range(5)] == [*NAMES, "rune-giant1"]
    assert d["train"][0] == str(base / "images" / "train")
    lines = open(d["train"][1]).read().split()
    assert len(lines) == 12 and all("/m1/" in x for x in lines)      # the smaller match is held out
    assert [x.split("/")[-2] for x in open(d["val"][1]).read().split()] == ["m2"]
    label = (store.root / "labels/m1/000000.txt").read_text().splitlines()
    assert label == ["1 0.250000 0.150000 0.300000 0.200000", "4 0.250000 0.150000 0.300000 0.200000"]  # no guesses


def test_base_with_other_classes_is_refused(store, tmp_path):
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(dict(names=["cat"])))
    set_label(store, "m1/000000", [box("knight")], "done")
    with pytest.raises(SystemExit):
        build(store.root, tmp_path)


def test_single_match_holds_out_its_end(store):
    for i in range(5):
        set_label(store, f"m1/{i:06d}", [box("knight")], "done")
    train, val, _ = split(store)
    assert [a["frame"] for _, a in val] == [4] and len(train) == 4


def test_missed_troop_is_flagged_by_its_hp_bar():
    bar = Detection((100, 100, 130, 108), 0.9, "bar", 0)
    knight = Detection((95, 112, 135, 160), 0.9, "knight", 0, track_id=1)
    assert _orphan_bars([bar, knight]) == []
    assert _orphan_bars([bar]) == [bar]


def test_match_counts_confusions():
    b, c = (0, 0, 10, 10), (50, 50, 60, 60)
    tp, fp, fn, mix = match([("knight0", 0.9, b), ("giant0", 0.8, c)], [("knight0", b), ("musketeer0", c)])
    assert (tp["knight0"], fp["giant0"], fn["musketeer0"], mix["musketeer0", "giant0"]) == (1, 1, 1, 1)


# -- reviewing a playing video

def track(i, cls, start, n, x=0.1, side=1, maybe=False, y=0.1):
    return dict(id=i, cls=cls, side=side, start=start, maybe=maybe, why="weak guess" if maybe else "", by="model",
                boxes=[[x, y, x + 0.2, y + 0.2]] * n)


@pytest.fixture
def match1(store):
    """100 played frames at 20 fps, a possible training image every half second."""
    d = store.root / "clips" / "game"
    for sub in ("play", "full"):
        (d / sub).mkdir(parents=True)
    for k in range(100):
        cv2.imwrite(str(d / "play" / f"{k}.jpg"), np.zeros((100, 50, 3), np.uint8))
    for k in range(0, 100, 10):
        cv2.imwrite(str(d / "full" / f"{k}.jpg"), np.full((200, 100, 3), 255, np.uint8))
    bar = dict(cls="bar", side=0, conf=0.9, box=[0.5, 0.5, 0.6, 0.52])
    (d / "scan.json").write_text(json.dumps(dict(
        video="game", fps=20.0, frames=100, start_s=5.0,
        samples={k: dict(frame=k * 3, w=100, h=200, ui=[bar]) for k in range(0, 100, 10)},
        tracks=[track("1", "witch", 0, 100), track("2", "witch", 50, 30, x=0.6), track("3", "bat", 0, 100, y=0.7, maybe=True)])))
    return Clip(store, "game")


def labels(c):
    return {i: (t["cls"], t["side"], t["start"], len(t["boxes"])) for i, t in c.tracks().items()}


def test_one_fix_covers_the_troops_whole_life_and_survives_a_restart(store, match1):
    match1.edit(dict(op="name", ids=["1"], cls="musketeer", side=0))
    assert labels(Clip(store, "game"))["1"] == ("musketeer", 0, 0, 100)
    assert labels(match1)["2"][0] == "witch"
    match1.edit(dict(op="undo"))
    assert labels(Clip(store, "game"))["1"] == ("witch", 1, 0, 100)


def test_fix_from_this_moment_on_splits_the_track(match1):
    match1.edit(dict(op="name", ids=["1"], cls="knight", side=1, at=40))
    assert (labels(match1)["1"], labels(match1)["1@40"]) == (("witch", 1, 0, 40), ("knight", 1, 40, 60))
    match1.edit(dict(op="remove", ids=["1@40"], at=70))
    assert labels(match1)["1@40"] == ("knight", 1, 40, 30)


@pytest.mark.parametrize("bad", [
    dict(op="name", ids=["1"], cls="../x", side=1), dict(op="name", ids=["1"], cls="knight", side=4),
    dict(op="name", ids=["9"], cls="knight", side=1), dict(op="remove", ids=[]), dict(op="watched", **{"from": 0, "to": 999}),
    dict(op="add", at=5, box=[0.1, 0.1, 0.1, 0.1], cls="knight", side=1), dict(op="add", at=5, box=[float("nan")] * 4, cls="knight", side=1),
    dict(op="name", ids=["1"], cls="knight", side=1, at=-3), dict(op="explode")])
def test_bad_edits_are_refused_and_nothing_is_saved(match1, bad):
    with pytest.raises(ValueError):
        match1.edit(bad)
    assert not (match1.dir / "fixes.json").exists() and match1.fixes["edits"] == []


def test_only_watched_parts_are_trained_on(store, match1):
    assert match1.training() == []
    match1.edit(dict(op="watched", **{"from": 0, "to": 45}))
    assert [t[0] for t in match1.training()] == [0, 20, 40]          # one a second
    match1.edit(dict(op="name", ids=["1"], cls="knight", side=1, at=30))
    assert [t[0] for t in match1.training()] == [0, 20, 30, 40]      # two where you fixed something
    match1.edit(dict(op="skip", **{"from": 15, "to": 25}))
    assert [t[0] for t in match1.training()] == [0, 30, 40]
    match1.edit(dict(op="unskip", at=20))
    assert len(match1.training()) == 4
    assert match1.export() == 4
    a = store.load("game.clip/000040")
    assert [(b["cls"], b["side"]) for b in a["boxes"]] == [("knight", 1), ("bar", 0)]
    assert a["boxes"][0]["xyxy"] == [10, 20, 30, 60] and a["video"] == "game" and a["status"] == "done"
    match1.edit(dict(op="undo"))
    assert match1.export() == 3 and len([f for f in store.ids() if f.startswith("game")]) == 3  # replaced, not added to


def test_unanswered_guess_is_greyed_out_instead_of_taught_as_background(store, match1):
    match1.edit(dict(op="watched", **{"from": 0, "to": 5}))
    match1.export()
    img = cv2.imread(str(store.image_path("game.clip/000000")))
    assert abs(int(img[160, 20, 0]) - 114) < 4 and img[40, 20, 0] > 250
    match1.edit(dict(op="remove", ids=["3"]))                        # answered: really nothing there
    match1.export()
    assert cv2.imread(str(store.image_path("game.clip/000000")))[160, 20, 0] > 250


def test_build_uses_watched_video(store, match1):
    match1.edit(dict(op="watched", **{"from": 0, "to": 99}))
    match1.edit(dict(op="name", ids=["1"], cls="rune-giant", side=1))
    d = yaml.safe_load(build(store.root, repeat=1).read_text())
    assert "rune-giant1" in d["names"].values()
    assert len(open(d["train"][0]).read().split()) + len(open(d["val"][0]).read().split()) == 10


def _textured(n=40, speed=3):
    rng = np.random.default_rng(0)
    ground, troop = rng.integers(60, 120, (300, 200), np.uint8), rng.integers(0, 255, (40, 30), np.uint8)
    ground, troop = cv2.GaussianBlur(ground, (5, 5), 0), cv2.GaussianBlur(troop, (5, 5), 0)
    out = []
    for k in range(n):
        f = ground.copy()
        f[20 + speed * k:60 + speed * k, 80:110] = troop
        out.append(f)
    return out


def test_drawn_box_follows_the_troop_both_ways_and_stops_at_the_models_label(match1):
    frames = _textured()
    at = lambda k: frames[k] if 0 <= k < len(frames) else None  # noqa: E731
    box = lambda k: [0.4, (20 + 3 * k) / 300, 0.55, (60 + 3 * k) / 300]  # noqa: E731
    fwd, back = follow(at, 20, box(20), 40, 1), follow(at, 20, box(20), -1, -1)
    assert len(fwd) == 19 and np.allclose(fwd[-1], box(39), atol=0.02)
    assert len(back) == 20 and np.allclose(back[-1], box(0), atol=0.02)
    assert len(follow(at, 20, box(20), 40, 1, lambda k: [("5", box(k))] if k >= 30 else [])) == 9


def test_drawing_again_corrects_the_path_and_only_confirmed_parts_are_trained_on(match1):
    b = lambda y: [0.4, y, 0.6, y + 0.1]  # noqa: E731
    match1.edit(dict(op="watched", **{"from": 0, "to": 99}))
    match1.edit(dict(op="remove", ids=["3"]))
    match1.edit(dict(op="add", at=10, box=b(0.3), cls="hero", side=1))
    match1.edit(dict(op="name", ids=["h1"], cls="musketeer", side=0))
    # two seconds later it's somewhere else; plain black frames can't be followed, so it's a straight line
    match1.edit(dict(op="move", id="h1", at=50, box=b(0.7)))
    x = match1.tracks()["h1"]
    assert (x["cls"], x["side"], x["start"], len(x["boxes"])) == ("musketeer", 0, 10, 41)
    assert np.allclose(x["boxes"][20], b(0.5)) and x["trust"] == [[10, 50]]
    match1.edit(dict(op="move", id="h1", at=99, box=b(0.7)))            # 2.45s: fine
    assert match1.tracks()["h1"]["trust"] == [[10, 99]]
    match1.edit(dict(op="undo"))
    match1.edit(dict(op="undo"))
    match1.edit(dict(op="move", id="h1", at=90, box=b(0.7)))            # 4s: too long to be sure of
    assert match1.tracks()["h1"]["trust"] == [[10, 15], [85, 90]]
    assert [t[0] for t in match1.training()] == [0, 10, 90]
    with pytest.raises(ValueError):
        match1.edit(dict(op="move", id="1", at=9, box=b(0.3)))


def test_link_joins_a_troop_that_was_hidden_and_fills_the_gap():
    row = lambda k, t, cls="knight", conf=0.8, x=0.1: (k, t, cls, 1, conf, [x, 0.1, x + 0.1, 0.2])  # noqa: E731
    t = link([row(k, 1) for k in range(0, 20, 2)] + [row(k, 2, x=0.12) for k in range(36, 50, 2)]
             + [row(k, 3, "witch" if k < 6 else "knight", x=0.7) for k in range(0, 20, 2)]
             + [row(4, 4, "giant", 0.3, 0.4)]                               # a flicker
             + [row(k, 5, "bat", 0.2, 0.1) for k in range(0, 20, 2)]        # second opinion on track 1
             + [row(k, 6, "bat", 0.2, 0.4) for k in range(0, 20, 2)], 20.0)
    assert [(x["cls"], x["start"], len(x["boxes"]), x["maybe"]) for x in t] == [
        ("knight", 0, 49, False), ("knight", 0, 19, False), ("bat", 0, 19, True)]


def test_spans_merge():
    assert add_span([[0, 5], [20, 30]], 6, 10) == [[0, 10], [20, 30]]
    assert add_span([[0, 5], [20, 30]], 3, 25) == [[0, 30]]


def test_scan_a_recording(store, tmp_path):
    from clashcv.config import ScreenConfig

    video = tmp_path / "my game.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 60, (400, 800))
    for i in range(240):
        out.write(np.full((800, 400, 3), i, np.uint8))
    out.release()
    calls = []

    def detector(frame):
        calls.append(1)
        i = int(frame[0, 0, 0])
        if not 60 <= i < 200:
            return []  # menu before, results screen after
        towers = [Detection((x, 200, x + 40, 260), 0.9, "queen-tower", 1) for x in (60, 180, 300)]
        return [*towers, Detection((100, 300 + i / 2, 140, 340 + i / 2), 0.8, "knight", 1)]

    name = clip.scan(video, detector, ScreenConfig(), store, auto_calibrate=False, progress=lambda *_: None)
    c = Clip(store, name)
    n = c.scan["frames"]
    assert name == "my_game" and abs(n - 140 / 3) < 5
    assert all(c.frame_path(k).exists() for k in range(n)) and not c.frame_path(n).exists()
    assert sorted(t["cls"] for t in c.tracks().values()) == ["knight", *["queen-tower"] * 3]
    c.edit(dict(op="watched", **{"from": 0, "to": n - 1}))
    seen = len(calls)
    clip.scan(video, detector, ScreenConfig(), store, progress=lambda *_: None)
    assert len(calls) == seen and Clip(store, name).fixes["watched"]  # a second run keeps your work


def test_server(store, match1):
    srv = make_server(store, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, body=None, **headers):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url + path, data, {"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        assert b"Review match" in call("/")[1]
        assert json.loads(call("/api/clips")[1]) == ["game"]
        s = json.loads(call("/api/clip/game")[1])
        assert s["frames"] == 100 and s["aliases"]["three-musketeers"] == "musketeer"
        assert call("/frame/game/3")[1][:2] == b"\xff\xd8"
        assert [call(p)[0] for p in ("/frame/game/../scan.json", "/frame/../3", "/frame/game/999", "/api/clip/nope")] == [404] * 4
        fix = dict(op="name", ids=["1"], cls="rune-giant", side=0)
        assert call("/api/clip/game", fix, Host="evil.example")[0] == 403
        assert call("/api/clip/game", fix, **{"Content-Type": "text/plain"})[0] == 400
        assert call("/api/clip/game", {"op": "name"})[0] == 400
        assert labels(Clip(store, "game"))["1"][0] == "witch"
        s = json.loads(call("/api/clip/game", fix)[1])
        assert s["edits"] == 1 and "rune-giant" in s["classes"]
        assert labels(Clip(store, "game"))["1"][:2] == ("rune-giant", 0)
    finally:
        srv.shutdown()
        srv.server_close()

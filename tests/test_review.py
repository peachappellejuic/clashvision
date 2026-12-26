import json
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest
import yaml

from clashcv.detection import Detection
from clashcv.review import ReviewStore, build
from clashcv.review.dataset import match, split
from clashcv.review.select import _orphan_bars, assess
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


def test_fix_carries_over_to_the_same_troop_in_unreviewed_frames_only(store):
    store.save("m1/000001", "done", store.load("m1/000001")["boxes"], [])
    b = store.load("m1/000000")["boxes"]
    b[0] = {**b[0], "cls": "musketeer", "by": "human"}
    n = store.save("m1/000000", "done", b, [{"track": 7, "from": "knight0", "cls": "musketeer", "side": 0}])
    assert n == 4  # frames 2-5 of the same video
    assert [x["cls"] for x in store.load("m1/000002")["boxes"]] == ["musketeer", "knight", "musketeer"]
    assert store.load("m1/000001")["boxes"][0]["cls"] == "knight"  # already reviewed
    assert store.load("m2/000000")["boxes"][0]["cls"] == "knight"  # other match


@pytest.mark.parametrize("bad", [dict(cls="../x"), dict(cls="Knight"), dict(side=4), dict(xyxy=[5, 5, 5, 5]),
                                 dict(xyxy=[float("nan")] * 4), dict(cls="?")])
def test_bad_labels_are_refused_and_nothing_is_changed(store, bad):
    before = store.load("m1/000000")
    with pytest.raises(ValueError):
        store.save("m1/000000", "done", [{**box("knight"), **bad}], [])
    assert store.load("m1/000000") == before


def test_card_names_can_be_typed_for_units(store):
    assert store.summary()["aliases"]["three-musketeers"] == "musketeer"


def test_build_mixes_datasets_and_appends_new_classes(store, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "data.yaml").write_text(yaml.safe_dump(dict(names=dict(enumerate(NAMES)))))
    for i in range(3):
        store.save(f"m1/{i:06d}", "done", [box("knight", 1), box("rune-giant", 1), box("musketeer", maybe=True)], [])
    store.save("m2/000000", "done", [box("knight")], [])
    store.save("m2/000001", "skipped", [box("knight")], [])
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
    store.save("m1/000000", "done", [box("knight")], [])
    with pytest.raises(SystemExit):
        build(store.root, tmp_path)


def test_single_match_holds_out_its_end(store):
    for i in range(5):
        store.save(f"m1/{i:06d}", "done", [box("knight")], [])
    train, val, _ = split(store)
    assert [a["frame"] for _, a in val] == [4] and len(train) == 4


def test_missed_troop_is_flagged_by_its_hp_bar():
    bar = Detection((100, 100, 130, 108), 0.9, "bar", 0)
    knight = Detection((95, 112, 135, 160), 0.9, "knight", 0, track_id=1)
    assert _orphan_bars([bar, knight]) == []
    assert _orphan_bars([bar]) == [bar]
    assert assess([bar], set())[0] > assess([bar, knight], set())[0]


def test_match_counts_confusions():
    b, c = (0, 0, 10, 10), (50, 50, 60, 60)
    tp, fp, fn, mix = match([("knight0", 0.9, b), ("giant0", 0.8, c)], [("knight0", b), ("musketeer0", c)])
    assert (tp["knight0"], fp["giant0"], fn["musketeer0"], mix["musketeer0", "giant0"]) == (1, 1, 1, 1)


def test_server(store):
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
        assert b"Review labels" in call("/")[1]
        assert json.loads(call("/api/summary")[1])["frames"][0]["score"] == 5  # hardest first
        assert call("/image/m1/000000")[1][:2] == b"\xff\xd8"
        assert call("/image/../classes")[0] == 404
        assert call("/api/summary", Host="evil.example")[0] == 403
        assert call("/api/frame/m1/000000", {"status": "done", "boxes": []}, **{"Content-Type": "text/plain"})[0] == 400
        assert call("/api/frame/m1/000000", {"status": "done", "boxes": [box("knight", 1)]})[0] == 200
        assert store.load("m1/000000")["boxes"][0]["side"] == 1
    finally:
        srv.shutdown()
        srv.server_close()

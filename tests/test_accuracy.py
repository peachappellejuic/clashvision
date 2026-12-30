"""Regression tests for misreads found on real match footage."""
import cv2
import numpy as np
import pytest

from clashcv.calibration import (AutoCalibrator, UI_ELIXIR, find_elixir_bar, grid_from_arena,
                                 tiles_to_box, tower_bars_from_grid)
from clashcv.config import ASPECT_PRESETS, ScreenConfig
from clashcv.constants import SIDE_ALLY, SIDE_ENEMY, units_for_card
from clashcv.detection import Detection, IoUTracker
from clashcv.perception import SmoothedElixir, TowerMonitor, fill_fraction
from clashcv.perception.gauges import _ELIXIR, _HP_RED1, _HP_RED2
from clashcv.perception.sar import ActionDetector, GameState, Unit

MAGENTA, TRACK, PANEL = (220, 40, 225), (122, 48, 5), (147, 72, 8)  # BGR, as in the game


def ui_frame(w, h, left, length, yc, elixir):
    """A frame with the game's elixir bar: drop icon, filled part, darker empty track."""
    f = np.full((h, w, 3), (60, 40, 60), np.uint8)
    f[int(h * 0.8):] = PANEL
    x0, x1 = int(left + UI_ELIXIR[0] * length), int(left + length)
    half = int(0.026 * length)
    cv2.rectangle(f, (x0, yc - half), (x1, yc + half), TRACK, -1)
    cv2.rectangle(f, (x0, yc - half), (int(x0 + (x1 - x0) * elixir / 10), yc + half), MAGENTA, -1)
    r = int(0.042 * length)
    cv2.circle(f, (int(left + r), yc), r, MAGENTA, -1)
    return f


@pytest.mark.parametrize("w,h,left,length,yc", [(828, 1792, 171, 632, 1720), (1088, 1440, 308, 620, 1402)])
@pytest.mark.parametrize("elixir", [2, 5, 9])
def test_finds_elixir_bar_on_phone_and_tablet(w, h, left, length, yc, elixir):
    x0, x1, y = find_elixir_bar(ui_frame(w, h, left, length, yc, elixir))
    assert x0 == pytest.approx(left, abs=0.02 * length)
    assert x1 == pytest.approx(left + length, abs=0.02 * length)
    assert y == pytest.approx(yc, abs=3)


def test_no_elixir_bar_no_calibration():
    assert find_elixir_bar(np.full((1792, 828, 3), 90, np.uint8)) is None


def _towers(dy=0.0, tw=44.3, th=35.4, x0=14.5, y0=197.6):
    out = []
    for side, row in ((SIDE_ENEMY, 7.8), (SIDE_ALLY, 26.85)):
        for col in (3.55, 14.5):
            x, y = x0 + col * tw, y0 + row * th + (dy if side == SIDE_ENEMY else 0)
            out.append(Detection((x - 60, y - 150, x + 60, y), 0.9, "queen-tower", side))
    return out


def test_grid_waits_for_a_still_camera_then_follows_real_changes():
    cfg = ScreenConfig()
    cal = AutoCalibrator(cfg)
    assert not any(cal.update_grid(_towers(dy=300 - 15 * i), 828, 1792) for i in range(20))  # match intro
    assert any(cal.update_grid(_towers(), 828, 1792) for _ in range(12))
    assert np.allclose(np.array(cfg.grid_box) * [828, 1792, 828, 1792], [14.5, 197.6, 812, 1330], atol=2)
    before = cfg.grid_box
    assert not any(cal.update_grid(_towers(), 828, 1792) for _ in range(12))  # stable: no re-lock
    assert any(cal.update_grid(_towers(y0=297.6), 828, 1792) for _ in range(25))
    assert cfg.grid_box != before


@pytest.mark.parametrize("ratio", sorted(ASPECT_PRESETS))
def test_presets_leave_no_stale_boxes(ratio):
    """apply_aspect used to move the cards but keep the elixir, next-card and tower boxes."""
    cfg = ScreenConfig()
    cfg.elixir_bar = cfg.next_card = (0, 0, 0, 0)
    cfg.tower_bars = {}
    cfg.apply_aspect(1000, int(1000 * ratio))
    assert cfg.elixir_bar[1] > cfg.cards[0][1] and cfg.next_card[2] > 0
    assert cfg.tower_bars == tower_bars_from_grid(grid_from_arena(cfg.arena))
    assert tiles_to_box((0, 0, 18, 32), cfg.grid_box) == pytest.approx(cfg.grid_box)


def test_bar_reader_ignores_text_highlight_and_ground():
    bar = np.full((14, 200, 3), TRACK, np.uint8)
    bar[:, :120] = MAGENTA
    bar[:, 5:45] = (250, 170, 250)  # flashing cost preview
    bar[:, 60:80] = 255             # text
    assert fill_fraction(bar, [_ELIXIR]) == pytest.approx(0.6, abs=0.02)
    hp = np.full((14, 100, 3), (70, 50, 97), np.uint8)
    hp[:, :23] = (80, 30, 223)
    hp[:, 97:] = (110, 100, 250)    # red ground just past the bar
    assert fill_fraction(hp, [_HP_RED1, _HP_RED2]) == pytest.approx(0.23, abs=0.02)


def test_elixir_glitch_is_ignored_but_a_real_drop_is_not():
    e = SmoothedElixir()
    assert [e.update(v, i / 10) for i, v in enumerate([9, 9, 0.1, 9, 9])] == [9, 9, 9, 9, 9]
    assert [e.update(v, 1 + i / 10) for i, v in enumerate([5, 5, 5])][-1] == 5


def test_destroyed_tower_reads_zero_not_full():
    m, names = TowerMonitor(), ["enemy_left", "enemy_right", "ally_left"]
    for i in range(10):
        hp = m.update({n: 0.1 for n in names}, set(names), i / 10)
    assert hp["enemy_left"] == pytest.approx(0.1) and m.alive() == {0: 3, 1: 3}
    for i in range(10, 40):  # tower gone; the red ground looks like a full bar
        hp = m.update({"enemy_left": 1.0, "enemy_right": 0.1, "ally_left": 0.1}, {"enemy_right", "ally_left"}, i / 10)
        assert hp["enemy_left"] != 1.0
    assert hp["enemy_left"] == 0.0 and m.alive()[1] == 2


def test_hidden_arena_does_not_destroy_towers():
    m, names = TowerMonitor(), ["enemy_left", "ally_left"]
    for i in range(10):
        m.update({n: 1.0 for n in names}, set(names), i / 10)
    for i in range(10, 60):
        m.update({n: None for n in names}, set(), i / 10)
    assert m.alive() == {0: 3, 1: 3}


def _det(cls, x, side=SIDE_ENEMY, conf=0.8):
    return Detection((x, 100, x + 20, 130), conf, cls, side)


def test_tracker_outvotes_a_one_frame_misclassification():
    tr = IoUTracker(min_hits=3)
    out = [tr.update([_det(c, 100 + i)]) for i, c in enumerate(["witch"] * 5 + ["giant"] + ["witch"] * 2)]
    assert [len(o) for o in out[:3]] == [0, 0, 1]
    assert {o[0].cls for o in out[2:]} == {"witch"} and len({o[0].track_id for o in out[2:]}) == 1


def test_tracker_lets_a_real_class_change_through():
    tr = IoUTracker(min_hits=3)
    out = [tr.update([_det(c, 100)]) for c in ["elixir-golem-big"] * 10 + ["elixir-golem-mid"] * 15]
    assert out[-1][0].cls == "elixir-golem-mid"


def test_tracker_follows_fast_small_units():
    tr = IoUTracker(min_hits=3)
    out = [tr.update([_det("skeleton", 100 + 17 * i)]) for i in range(8)]  # barely any overlap
    assert len({o[0].track_id for o in out if o}) == 1


def _play(events, fps=10, n=60, units=lambda i: []):
    """Run ActionDetector on slot 0 with events {frame: (card, elixir)}."""
    ad, out, cur = ActionDetector(), [], None
    for i in range(n):
        cur = events.get(i, cur)
        out += ad.update(GameState(i, None, cur[1], [cur[0], "cannon", "musketeer", "knight"], [1.0] * 4,
                                   units(i), {}, t=i / fps))
    return out


def test_play_found_when_elixir_drops_after_the_card_leaves():
    acts = _play({0: ("hog-rider", 8), 10: ("empty", 8), 16: ("empty", 4), 24: ("the-log", 5)})
    assert [(a.card, a.frame_idx, a.tile) for a in acts] == [("hog-rider", 16, None)]


def test_cancelled_drag_and_slide_in_animation_are_not_plays():
    assert _play({0: ("ice-spirit", 8), 10: ("empty", 8), 30: ("ice-spirit", 9)}) == []
    assert _play({0: ("ice-spirit", 8), 10: ("cannon", 8), 11: ("ice-spirit", 8)}) == []


def test_misread_card_without_elixir_drop_is_not_a_play():
    assert _play({0: ("ice-spirit", 8), 10: ("heal-spirit", 8), 20: ("ice-spirit", 8)}) == []


def test_spell_target_comes_from_the_cost_popup():
    def units(i):
        if i < 16:
            return []
        ball = Unit("fireball", SIDE_ALLY, (9.0, 25.0 - i / 4), (0, 0, 1, 1), 1, 0.9)
        return [ball, Unit("elixir", SIDE_ALLY, (3.5, 6.0), (0, 0, 1, 1), 2, 0.9)]
    acts = _play({0: ("fireball", 8), 10: ("empty", 8), 16: ("empty", 4), 24: ("the-log", 5)}, units=units)
    assert [(a.card, a.tile) for a in acts] == [("fireball", (3, 7))]


def test_units_for_card_uses_detector_names():
    assert "royal-hog" in units_for_card("royal-hogs")
    assert units_for_card("skeletons-evolution")[:2] == ["skeleton-evolution", "skeleton"]
    assert units_for_card("knight-evolution") == ["knight", "knight-evolution", "knight-hero"]


def test_brief_hp_misread_is_ignored():
    m, names = TowerMonitor(), ["enemy_left", "ally_left"]
    seen = [m.update({"enemy_left": 1.0, "ally_left": 0.5 if i in (12, 13) else 0.86}, set(names), i / 10)["ally_left"]
            for i in range(30)]
    assert set(seen) == {0.86}


def test_king_bar_growing_into_view_is_not_damage():
    m, names = TowerMonitor(), ["enemy_king", "enemy_left"]
    raw = [None] * 10 + [0.2, 0.5, 0.8] + [0.99] * 20
    seen = [m.update({"enemy_king": v, "enemy_left": 1.0}, set(names), i / 10)["enemy_king"]
            for i, v in enumerate(raw)]
    assert set(seen) == {None, 0.99}

"""Add classes to a trained YOLOv8 detector without forgetting the old ones.

Ultralytics drops the whole classification layer when the number of classes changes.
Here every old class keeps its weights, and a new one starts from its closest relative:
the same unit on the other side, or the normal version of an evolution or hero.
"""
from __future__ import annotations

import re
from pathlib import Path


def relative(name: str, known) -> str | None:
    base, side = (name[:-1], name[-1]) if name[-1] in "01" else (name, "")
    plain = re.sub(r"-(evolution|hero)$", "", base)
    other = {"0": "1", "1": "0"}.get(side, "")
    tries = [plain + side, base + other, plain + other]
    return next((t for t in tries if t in known and t != name), None)


def grow(weights: str | Path, names: list[str], out: str | Path) -> Path:
    """Save a copy of `weights` that knows `names`; classes are matched by name."""
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    old = YOLO(str(weights))
    row = {n: i for i, n in old.names.items()}
    src = [row.get(n, row.get(relative(n, row) or "")) for n in names]
    cfg = {**old.model.yaml, "nc": len(names)}
    new = DetectionModel(cfg, ch=cfg.get("ch", cfg.get("channels", 3)), verbose=False)
    a, b = old.model.float().state_dict(), new.state_dict()
    for k, v in b.items():
        if k not in a:
            raise ValueError(f"{weights} doesn't look like a YOLO detector ({k} is missing)")
        if a[k].shape == v.shape:
            v.copy_(a[k])
        elif a[k].shape[0] == len(row) and v.shape[0] == len(names) and a[k].shape[1:] == v.shape[1:]:
            for i, j in enumerate(src):
                if j is not None:
                    v[i] = a[k][j]
        else:
            raise ValueError(f"can't add classes to {weights}: {k} is {tuple(a[k].shape)}, needs {tuple(v.shape)}")
    new.load_state_dict(b)
    new.names = dict(enumerate(names))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    old.model = new
    torch.save({"model": new.half(), "train_args": {"task": "detect"}}, out)
    return out


def for_dataset(weights: str | Path, data: str | Path) -> str:
    """`weights`, grown first if the dataset has classes the detector doesn't know."""
    import yaml
    from ultralytics import YOLO

    p = Path(weights)
    if not p.is_file() or p.suffix != ".pt" or not Path(data).is_file():
        return str(weights)  # e.g. "yolov8s.pt", which Ultralytics downloads itself
    n = yaml.safe_load(Path(data).read_text())["names"]
    names = [n[k] for k in sorted(n)] if isinstance(n, dict) else n
    have = YOLO(str(p)).names
    if list(have.values()) == names or not set(have.values()) & set(names):
        return str(p)
    try:
        out = grow(p, names, p.with_name(f"{p.stem}_{len(names)}classes.pt"))
    except ValueError as e:  # e.g. under 100 classes, where YOLO's inner layers change size too
        print(f"note: {e}; the class layer will be learned again from scratch")
        return str(p)
    print(f"{len(set(names) - set(have.values()))} new classes; kept what {p.name} knows -> {out}")
    return str(out)

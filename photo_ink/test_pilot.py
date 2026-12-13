"""Offline regression tests for assistant parsing, edge scoring and image grouping."""

import numpy as np
from pen import execute, final
from PIL import Image
from protocol import KEYS, META, TEST, check_ex, group, prompt
from score import Target

STROKE = """```python
pen.start(120,110)
pen.curve_to([(140,130),(170,220),(240,260)])
```"""


def test_fence_and_fallback():
    first = check_ex(execute(STROKE))
    assert first.ok
    doubled = check_ex(execute(STROKE.replace("python\n", "python\npython\n")))
    assert doubled.ok and doubled.pen._points == first.pen._points
    assert final(first, "KEEP_DRAWING")[1] == "keep"
    assert final(first, "missing script")[1] == "fallback"
    assert execute(STROKE.replace("pen.start", "import math\npen.start")).ok
    assert not execute(STROKE.replace("pen.start", "import random\npen.start")).ok


def test_image_context():
    first = execute(STROKE)
    history = prompt(Image.new("RGB", (256, 256), "beige"), STROKE, first)
    g = group(history, [STROKE, "KEEP_DRAWING"], [0.2, 0.4])
    assert [x.size for x in g["images"]] == [(512, 512), (1032, 512)]
    assert [m["role"] for m in g["prompt"]] == ["system", "user", "assistant", "user"]
    assert len(g["completions"]) == len(g["rewards"]) == 2


def test_split_identity():
    assert len(KEYS) == 12 and len(TEST) == 4
    assert all(len({r[field] for r in META.values()}) == 16 for field in ("object_id", "rgb"))


def test_target_features(tmp_path):
    photo = np.full((256, 256, 3), 255, dtype=np.uint8)
    photo[40:210, 50:190] = 30
    t = Target(Image.fromarray(photo), np.full(photo.shape[:2], 255, np.uint8))
    path = tmp_path / "features.npz"
    np.savez(path, **{k: getattr(t, k) for k in ("points", "tangent", "inner", "weight", "protected")})
    portable = Target.from_archive(path)
    close = [(100, 80), (100, 420), (380, 420), (380, 80), (100, 80)]
    shifted = np.asarray(close) + 72
    for target in (portable, t):
        assert target.score(close)["score"] > target.score(shifted)["score"]

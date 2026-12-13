"""Control brightness independently of distance, orientation and path length."""

import numpy as np
from PIL import Image
from score import Target


def field(fill):
    image = np.full((256, 256, 3), fill, np.uint8)
    image[30:226, :55] = 0
    return Target(Image.fromarray(image), np.full((256, 256), 255, np.uint8))


def test_negative_space():
    bright = field(245)
    dark = field(95)
    contour = [(110, 95), (110, 420)]
    path = contour + [(220, 420), (220, 180), (228, 180), (228, 420), (236, 420), (236, 180)]
    a, b = bright.score(path), dark.score(path)
    assert bright.score(contour)["clean"] == 1
    assert bright.score(contour + [(138, 420)])["clean"] == 1
    assert 0 < a["clean"] < b["clean"] == 1
    assert a["score"] < b["score"]
    assert bright.score([])["score"] == 0
    assert bright.score([(0, 0), (0, 0)])["score"] == 0
    assert abs(a["clean"] - bright.score(contour + [(165, 420)] + path[2:])["clean"]) < 1e-6


def test_repeated_visits():
    bright = field(245)
    straight = np.column_stack((np.arange(50, 210), np.full(160, 100)))
    loops = np.vstack([straight[50:90], straight[50:90][::-1]] * 2)
    assert bright.negative_space(loops)[1] < bright.negative_space(straight)[1]

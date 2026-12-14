"""Check the physical nib, not just the pen program's requested widths."""

import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest
from continuous_line_art_rl import dsl, pressure
from pen import execute, render
from PIL import Image
from protocol import PRESSURE, SYSTEM, as_messages, prompt, sample_hash


def measured(ink):
    # Integrated alpha in each column of a horizontal stroke is its rendered width.
    return ((255.0 - np.asarray(ink)[:, :, 0]) / 237.0).sum(axis=0)


@pytest.mark.parametrize("endpoint", ["(310,260)", "[(310,260)]"])
@pytest.mark.parametrize("width", ["", ",w=1.7"])
def test_curve_endpoint_matches_last_waypoint_with_pressure(endpoint, width):
    start = "```python\npen.start(70,90,w=0.7)\npen.curve_to("
    expected = execute(start + f"[(120,106),(200,170),(310,260)]{width})\n```")
    actual = execute(start + f"[(120,106),(200,170)],{endpoint}{width})\n```")
    assert actual.ok and expected.ok
    np.testing.assert_array_equal(actual.pen._points, expected.pen._points)
    np.testing.assert_array_equal(actual.pen._weights, expected.pen._weights)


def test_positional_width_and_malformed_endpoints():
    prefix = "```python\npen.start(50,60)\npen.curve_to([(80,100),(200,220)],"
    original = execute(prefix + "1.3,True)\n```")
    named = execute(prefix + "w=1.3,corner=True)\n```")
    assert original.ok and named.ok
    np.testing.assert_array_equal(original.pen._weights, named.pen._weights)
    for args in ["1.3,w=1.5", "[(20,30),(40,50)]", "(600,270)"]:
        assert not execute(prefix + args + ")\n```").ok


def test_pressure_step_softens_across_join_without_moving_path():
    pen = dsl.SingleLinePen().start(30, 256, 0.45).line_to(256, 256).weight(2.2).line_to(480, 256)
    points = list(pen._points)
    weights = list(pen._weights)
    dist, radii = pressure.profile(pen)
    assert np.allclose(dist, points)
    assert np.all(np.diff(radii) >= -1e-10)
    assert np.max(np.diff(radii) / np.diff(dist[:, 0])) < 0.2
    width = measured(dsl.render_png(pen))
    assert width[215] == pytest.approx(1.44, abs=0.015)
    assert 3.2 < width[256] < 4.8
    assert width[299] == pytest.approx(7.04, abs=0.015)
    assert np.max(np.abs(np.diff(width[64:448]))) < 0.41
    assert pen._points == points and pen._weights == weights


def test_fractional_taper_is_monotonic_and_scales():
    pen = dsl.SingleLinePen().start(40, 240, 0.45).line_to(472, 240, w=2.2)
    widths = measured(dsl.render_png(pen))[60:452]
    assert np.diff(widths).min() >= -1e-6
    assert len(np.unique(widths.round(2))) > 330
    twice = measured(dsl.render_png(pen, size=1024))[120:904]
    assert np.allclose(twice.reshape(-1, 2).mean(axis=1) / 2, widths, atol=0.012)


def test_constant_width_and_duplicate_point():
    pen = dsl.SingleLinePen().start(80, 180, 0.78).line_to(320, 180)
    pen._points.insert(1, pen._points[0])
    pen._weights.insert(1, 0.78)
    assert np.allclose(measured(dsl.render_png(pen))[90:310], 3.2 * 0.78, atol=0.01)
    assert "nan" not in dsl.render_svg(pen)


def test_sandbox_and_vector_continuity():
    ex = execute("""pen.start(48,260,w=.45)
pen.cubic_to((70,16),(196,432),(256,188),w=2.2)
pen.weight(.45)
pen.quad_to((340,460),(462,260))
pen.line_to(400,320,w=1.35)
pen.loop_to(428,320,28,w=.65)""")
    assert ex.ok, ex.error
    ink = np.asarray(render(ex))[:, :, 0]
    assert cv2.connectedComponents((ink < 220).astype(np.uint8))[0] == 2
    assert not np.array_equal(ink, np.asarray(render(ex, recorded=True))[:, :, 0])
    svg = ET.fromstring(dsl.render_svg(ex.pen, size=2048))
    (path,) = svg.findall("{http://www.w3.org/2000/svg}path")
    assert path.attrib["fill-rule"] == "nonzero"
    assert "stroke-width" not in path.attrib
    assert path.attrib["d"].count(" A") == 2 * (len(pressure.profile(ex.pen)[0]) - 1)


def test_live_pressure_guidance_preserves_frozen_prompt():
    photo = Image.new("RGB", (256, 256), "white")
    recorded = prompt(photo, recorded=True)
    live = prompt(photo)
    assert recorded[0][1] == SYSTEM and PRESSURE not in SYSTEM
    assert PRESSURE in live[0][1]
    assert recorded[1][2].tobytes() == live[1][2].tobytes()
    assert sample_hash(as_messages(recorded)[0], 7) != sample_hash(as_messages(live)[0], 7)

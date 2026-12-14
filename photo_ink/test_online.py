"""Test the photo trajectory and gradient locally without a GPU or judge credentials."""

import json
from types import SimpleNamespace

import online_live
import pytest
import torch
from pen import execute
from photo_gspo import digest, gspo, replay
from photo_turns import pen_prefix, revise, start, visible_reply
from PIL import Image
from protocol import ASK, PRESSURE, SYSTEM, grid, prompt
from test_pilot import STROKE


def test_sequence_ratio_and_gradient():
    current = torch.tensor([-0.5, -2.5], requires_grad=True)
    loss, ratio = gspo(current, torch.tensor([-1.0, -2.0]), 2.0)
    # Equal and opposite token shifts cancel, even though both would clip token-wise.
    assert ratio.item() == pytest.approx(1)
    loss.backward()
    assert current.grad.tolist() == pytest.approx([-1, -1])
    with pytest.raises(ValueError, match="one behavior"):
        gspo(current, torch.zeros(1), 1)


@pytest.mark.parametrize(("adv", "shift"), [(1.0, 0.04), (-1.0, -0.04)])
def test_gspo_clips_the_whole_turn(adv, shift):
    old = torch.tensor([-2.0, -1.0])
    policy = (old + shift).requires_grad_()
    loss, _ = gspo(policy, old, adv)
    loss.backward()
    assert policy.grad.abs().sum().item() == 0
    assert loss.item() == pytest.approx(-adv - 0.005)


def test_fingerprint_tracks_bfloat16():
    params = {"lora": torch.zeros(3, dtype=torch.bfloat16)}
    before = digest(params)
    params["lora"][0] = 0.001
    assert digest(params) != before


@pytest.mark.parametrize(
    ("reply", "action", "expected"),
    [("KEEP_DRAWING", "keep", 0.52), ("missing", "fallback", 0.37), (STROKE, "refined", 0.52)],
)
def test_terminal_grading(monkeypatch, tmp_path, reply, action, expected):
    calls = []

    def verify(images, *, cached_only):
        assert not cached_only and len(images) == 2
        calls.append(images)
        return {"likeness": 80, "details": 80, "craft": 80, "text": False}

    monkeypatch.setattr(online_live, "ask", verify)
    scorer = SimpleNamespace(score=lambda points: {"score": 0.4})
    photo = Image.new("RGB", (256, 256), "white")
    turns = [{"text": STROKE, "complete": True}, {"text": reply, "complete": True}]
    grade = online_live.grade(scorer, photo, execute(STROKE), turns, tmp_path)
    assert grade["action"] == action and grade["reward"] == pytest.approx(expected)
    assert (
        calls[0][1].tobytes()
        == Image.open(tmp_path / "final.png").resize((448, 448), Image.Resampling.LANCZOS).tobytes()
    )
    turns[0]["complete"] = False
    assert online_live.grade(scorer, photo, execute(STROKE), turns, tmp_path)["reward"] == 0
    assert len(calls) == 1


def test_repair_or_inspect():
    photo = Image.new("RGB", (256, 256), "white")
    bad = online_live.checked(execute("missing"))
    history = start(photo.resize((512, 512)), "system", "ask")
    assert "pen.curve_to" in history[0][1] and "pen.cubic_to" not in history[0][1]
    assert "endpoint" in history[0][1] and "pressure" in history[0][1].lower()
    repair = revise(history, "missing", bad)
    assert "failed" in repair[-1][1] and repair[-1][2] is None
    good = online_live.checked(execute(STROKE))
    inspect = revise(history, STROKE, good)
    assert "KEEP_DRAWING" in inspect[-1][1] and inspect[-1][2].size == (1032, 512)
    cfg = SimpleNamespace(prefill_start=True)
    assert pen_prefix(history, cfg) == pen_prefix(repair, cfg) == "```python\npen.start("
    assert pen_prefix(inspect, cfg) == pen_prefix(history, SimpleNamespace()) == ""
    assert execute(pen_prefix(history, cfg) + "60,60)\npen.curve_to([(80,120),(220,224)])\n```").ok


def test_open_response_extracts_only_the_public_script():
    names = ["message_model", "content_thinking", "content_text", "end_message", "content_model_end_sampling"]
    ids = {f"<|{name}|>": i for i, name in enumerate(names)}
    tok = SimpleNamespace(convert_tokens_to_ids=ids.get, decode=lambda x, **kw: str(x))
    seq = [0, 1, 41, 3, 0, 2, 42, 43, 3, 4]
    assert visible_reply(tok, seq) == "[42, 43]"
    assert visible_reply(tok, seq[4:]) == "[42, 43]"
    assert visible_reply(tok, seq[:-1]) == ""
    assert visible_reply(tok, [0, 1, 41, 3, 4]) == ""
    assert visible_reply(tok, [0, 2, 42, 4]) == ""


def test_original_words_and_overlay_with_smooth_pressure():
    photo = Image.new("RGB", (256, 256), "beige")
    history = start(grid(photo), SYSTEM, ASK, compact=False)
    first = online_live.checked(execute(STROKE))
    actual = revise(history, STROKE, first, compact=False, original=True)
    expected = prompt(photo, STROKE, first, recorded=True)
    assert [(r, t) for r, t, _ in actual] == [(r, t) for r, t, _ in expected]
    smooth = prompt(photo, STROKE, first)
    for i in (1, 3):
        assert actual[i][2].tobytes() == smooth[i][2].tobytes()


def test_clean_revision_only_changes_the_inspection_text():
    history = start(Image.new("RGB", (512, 512)), SYSTEM, ASK, compact=False)
    for text in (STROKE, "bad code"):
        first = online_live.checked(execute(text))
        original = revise(history, text, first, compact=False, original=True)
        updated = revise(history, text, first, compact=False, original=True, clean_revision=True)
        assert updated[:-1] == original[:-1]
        if first.ok:
            assert "zigzags across bright areas" in updated[-1][1]
            assert "KEEP_DRAWING" in updated[-1][1]
            assert "zigzags" not in original[-1][1]
            assert updated[-1][2].tobytes() == original[-1][2].tobytes()
        else:
            assert updated == original


def test_fresh_two_turn_eval(monkeypatch):
    import online_eval  # noqa: PLC0415 - eval loads the transformers stack

    calls = []

    def sample(_model, _proc, histories, _cfg):
        calls.append(histories)
        return [
            {"text": s, "complete": True} for s in ([STROKE] * 2 if len(calls) == 1 else ["KEEP_DRAWING", "no code"])
        ]

    monkeypatch.setattr(online_eval, "sample", sample)
    scorer = SimpleNamespace(score=lambda points: {"score": 0.4})
    tasks = [(key, Image.new("RGB", (512, 512)), scorer) for key in ("a", "b")]
    rows = online_eval.evaluate(None, None, None, tasks)
    assert len(calls) == 2 and len(calls[0][0]) == 2 and calls[1][0][2][1] == STROKE
    assert calls[1][0][3][2].size == (1032, 512)
    assert [r["score"] for r in rows] == [0.4, 0]


def test_review_prompt_matches_recorded_wording():

    photo = Image.new("RGB", (256, 256), "beige")
    first = online_live.checked(execute(STROKE))
    history = start(grid(photo), SYSTEM + "\n" + PRESSURE, ASK, compact=False)
    for reply, ex in [(STROKE, first), ("malformed", execute("malformed"))]:
        actual = revise(history, reply, ex, compact=False)
        expected = prompt(photo, reply, ex)
        assert [(r, t) for r, t, _ in actual] == [(r, t) for r, t, _ in expected]
        assert actual[1][2].tobytes() == expected[1][2].tobytes()


def test_keyless_replay_preserves_turns(tmp_path):

    (tmp_path / "start.json").write_text(json.dumps({"key": "bird"}))
    folder = tmp_path / "try-0"
    folder.mkdir()
    (folder / "grade.json").write_text(json.dumps({"reward": 0.33}))
    for name, text in [("draft", STROKE), ("edit", "KEEP_DRAWING")]:
        online_live.save_turn(
            {
                "images": [Image.new("RGB", (4, 4), "navy")],
                "text": text,
                "completion_input_ids": [2, 3],
                "old_logps": [-0.12, -0.33],
            },
            folder,
            name,
        )
    [(reward, (draft, edit))] = replay(tmp_path, 1, "bird")
    assert reward == 0.33 and draft["text"] == STROKE and edit["text"] == "KEEP_DRAWING"
    assert draft["old_logps"] == [-0.12, -0.33] and edit["images"][0].getpixel((0, 0)) == (0, 0, 128)
    with pytest.raises(ValueError, match="Wrong photo order"):
        replay(tmp_path, 1, "vase")

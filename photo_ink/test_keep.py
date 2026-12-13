"""The explicit keep is the unmodified draft and uses its original mixed score."""

import pytest
from build import add_keep
from judge import ask
from PIL import Image


def draft():
    return {
        "valid": True,
        "action": "draft",
        "key": "example",
        "sample": "draft2",
        "reward": 0.52,
        "judge": 0.8,
        "deterministic": {"score": 0.4},
        "sonnet": {"likeness": 80, "details": 80, "craft": 80, "text": False},
    }


def test_keep_restores_singleton_and_reuses_both_labels():
    texts, rewards = ["edit"], [0.32]
    item = draft()
    record = add_keep(texts, rewards, item)
    assert texts == ["edit", "KEEP_DRAWING"] and rewards == [0.32, 0.52]
    assert record["source"] == item["sample"] and record["origin"] == "explicit"
    assert record["deterministic"] == item["deterministic"]
    assert record["sonnet"] == item["sonnet"]
    assert record["reward"] == pytest.approx(0.7 * item["deterministic"]["score"] + 0.3 * item["judge"])


def test_no_keep_bonus_or_duplicate():
    texts, rewards = ["edit"], [0.65]
    add_keep(texts, rewards, draft())
    assert add_keep(texts, rewards, draft()) is None
    assert texts.count("KEEP_DRAWING") == 1 and rewards == [0.65, 0.52]
    with pytest.raises(ValueError, match="inconsistent"):
        add_keep(texts, [0.65, 0.54], draft())


def test_reject_broken_draft():
    with pytest.raises(ValueError, match="valid starting draft"):
        add_keep([], [], {**draft(), "valid": False})


def test_missing_cached_judgment_cannot_charge(tmp_path, monkeypatch):
    monkeypatch.setattr("judge.OUT", tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        "judge.urllib.request.urlopen", lambda *args, **kwargs: pytest.fail("unexpected network access")
    )
    with pytest.raises(ValueError, match="Missing cached grade"):
        ask([Image.new("RGB", (16, 16))] * 2, cached_only=True)

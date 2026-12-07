"""Single-hit classification heuristic tests."""

from __future__ import annotations

import numpy as np
import pytest

from drum_transcription.inference.classify_hit import scores_from_probabilities


def test_scores_from_probabilities_takes_max_over_time() -> None:
    probs = np.array(
        [
            [0.1, 0.2, 0.05],
            [0.4, 0.9, 0.1],
            [0.2, 0.3, 0.8],
        ],
        dtype=np.float32,
    )
    result = scores_from_probabilities(
        probs,
        ("kick", "snare", "hihat_closed"),
        min_score=0.3,
    )
    assert result.scores == pytest.approx({"kick": 0.4, "snare": 0.9, "hihat_closed": 0.8})
    assert result.percentages["snare"] == pytest.approx(90.0)
    assert result.top_class == "snare"
    assert result.predicted == ("kick", "snare", "hihat_closed")


def test_scores_from_probabilities_respects_min_score() -> None:
    probs = np.array([[0.9, 0.1, 0.2]], dtype=np.float32)
    result = scores_from_probabilities(
        probs,
        ("kick", "snare", "hihat_closed"),
        min_score=0.3,
    )
    assert result.predicted == ("kick",)
    assert result.top_class == "kick"


def test_scores_from_probabilities_empty_time() -> None:
    probs = np.zeros((0, 3), dtype=np.float32)
    result = scores_from_probabilities(probs, ("kick", "snare", "hihat_closed"))
    assert result.scores == {"kick": 0.0, "snare": 0.0, "hihat_closed": 0.0}
    assert result.predicted == ()

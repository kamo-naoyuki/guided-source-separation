from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from gss_validation.validate import (
    MUSAN_BACKGROUND,
    SR,
    add_musan_background,
    match_blind_sources,
    perturb_activity,
)


def test_match_blind_sources_finds_unique_output_per_reference():
    references = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    outputs = np.array(
        [
            [0.01, 0.99, 0.01, 0.99],
            [0.99, 0.01, 0.99, 0.01],
            [0.5, 0.5, -0.5, -0.5],
        ]
    )

    assert match_blind_sources(references, outputs) == (1, 0)


def test_zero_jitter_preserves_activity_without_mutating_input():
    activity = np.array([[True, False, True, True], [False, True, False, False]])
    original = activity.copy()
    result, dropped = perturb_activity(activity, 0, 42)
    np.testing.assert_array_equal(result, original)
    assert dropped == 0
    result[:] = False
    np.testing.assert_array_equal(activity, original)


def test_jitter_clips_unions_and_counts_inverted_intervals(monkeypatch):
    activity = np.zeros((1, 12), dtype=bool)
    activity[0, 0:2] = True
    activity[0, 4:6] = True
    activity[0, 8:9] = True
    activity[0, 10:12] = True
    rng = Mock()
    rng.integers.return_value = np.array([[-2, 2], [-1, 1], [1, -1], [0, 2]])
    monkeypatch.setattr(np.random, "default_rng", lambda seed: rng)

    result, dropped = perturb_activity(activity, 20, 42)
    expected = np.zeros_like(activity)
    expected[0, :7] = True
    expected[0, 10:] = True
    np.testing.assert_array_equal(result, expected)
    assert dropped == 1


def test_jitter_is_seeded_and_rejects_off_grid_shift():
    activity = np.zeros((2, 100), dtype=bool)
    activity[:, 20:80] = True
    first, _ = perturb_activity(activity, 100, 42)
    repeat, _ = perturb_activity(activity, 100, 42)
    other, _ = perturb_activity(activity, 100, 43)
    np.testing.assert_array_equal(first, repeat)
    assert not np.array_equal(first, other)
    with pytest.raises(ValueError, match="nonnegative multiple"):
        perturb_activity(activity, 15, 42)


def test_musan_snr_uses_clean_speech_and_adds_spatial_noise(tmp_path):
    path = tmp_path / MUSAN_BACKGROUND
    path.parent.mkdir(parents=True)
    rng = np.random.default_rng(42)
    refs = rng.normal(0, 0.1, (2, 1600)).astype(np.float32)
    mix = rng.normal(0, 0.3, refs.shape).astype(np.float32)
    sf.write(path, rng.standard_normal(2000), SR, subtype="FLOAT")
    before = mix.copy()
    added = add_musan_background(tmp_path, mix, refs) - before
    np.testing.assert_array_equal(mix, before)
    ratio_db = 20 * np.log10(np.linalg.norm(refs.sum(0)) / np.linalg.norm(added[0]))
    assert ratio_db == pytest.approx(10, abs=1e-5)
    assert added[1, 0] == 0
    np.testing.assert_allclose(added[1, 1:], 0.95 * added[0, :-1], atol=1e-7)

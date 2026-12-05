import numpy as np
import pytest
import torch

from tools.run_toyoshima_concentration_transfer import (
    PRE, POST, DT, physical_nacl, recording_contrasts, relative_nacl, score_contrasts,
)


def test_toyoshima_uses_recorded_plateaus_instead_of_identical_onsets():
    meta = [{"event_idx": i, "polarity": direction, "step_duration_s": 30.}
            for i, direction in enumerate(("down", "up"))]
    waveform = physical_nacl(meta, PRE, POST, DT)
    torch.testing.assert_close(waveform[:, [0, PRE - 1, PRE, -1]],
                               torch.tensor([[50., 50., 25., 25.], [25., 25., 50., 50.]]))
    drive = relative_nacl(waveform)
    torch.testing.assert_close(drive[:, :PRE], torch.zeros(2, PRE))
    torch.testing.assert_close(drive[:, PRE:], torch.tensor([[-1.], [1.]]).expand(2, POST))
    with pytest.raises(ValueError, match="subsequent NaCl switch"):
        physical_nacl([{**meta[0], "step_duration_s": 29.}], PRE, POST, DT)


def test_sensory_contrasts_are_directional_and_masked_by_recording():
    directions = np.tile(["down", "down", "up", "up"], 3)
    rec_ids = np.repeat([20, 21, 22], 4)
    observed = np.zeros((12, PRE + POST, 1))
    observed[:4, :PRE] = 7.
    observed[:2, PRE:] = 6.  # down response -1
    observed[2:4, PRE:] = 9.  # up response +2
    observed[4:6, PRE:] = 1.  # opposite preference in another recording
    observed[6:8, PRE:] = -1.
    predicted = observed.copy()
    mask = np.ones_like(observed, dtype=bool)
    observed[0, PRE] = 1e9  # masked frame must not change the contrast
    mask[0, PRE] = False
    mask[10:, PRE:] = False  # no support for one direction in recording 22
    rows = recording_contrasts(observed, predicted, mask, rec_ids, directions, {"ASEL": 0})
    assert [r["recording"] for r in rows] == [20, 21]
    assert [r["observed_up"] - r["observed_down"] for r in rows] == [3., -2.]
    assert score_contrasts(rows)["contrast_rmse"] == 0.
    assert score_contrasts(rows)["sign_agreement"] == 1.

    flat = recording_contrasts(observed, np.zeros_like(predicted), mask, rec_ids, directions, {"ASEL": 0})
    assert score_contrasts(flat)["contrast_rmse"] == pytest.approx(np.sqrt(6.5))
    assert score_contrasts(flat)["sign_agreement"] == 0.5

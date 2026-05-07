import torch

from latent_briefing.masking import global_position_scores, mad_threshold_mask


def test_mad_mask_known_scores() -> None:
    scores = torch.tensor([1.0, 1.0, 2.0, 10.0, 11.0])

    mask = mad_threshold_mask(scores, threshold=1.0, min_keep=1)

    assert mask.tolist() == [False, False, False, True, True]


def test_global_scores_uniform_average() -> None:
    scores = torch.tensor([[[1.0, 3.0]], [[5.0, 7.0]]])

    global_scores = global_position_scores(scores)

    assert torch.allclose(global_scores, torch.tensor([3.0, 5.0]))

from copy import deepcopy

import pytest
import torch
from torch import nn

from kostyl.ml.optim.optimizers.muon_adamw import MuonAdamW


def _optimizer(layer: nn.Linear) -> MuonAdamW:
    return MuonAdamW(
        [
            {"params": [layer.weight], "algorithm": "muon"},
            {"params": [layer.bias], "algorithm": "adamw"},
        ]
    )


def _step(layer: nn.Linear, optimizer: MuonAdamW) -> None:
    optimizer.zero_grad()
    layer(torch.ones(1, layer.in_features)).square().sum().backward()
    optimizer.step()
    return


@pytest.mark.parametrize("algorithm", [None, "typo", "muon"])
def test_invalid_checkpoint_preserves_optimizer(algorithm: str | None) -> None:
    layer = nn.Linear(3, 2)
    optimizer = _optimizer(layer)
    _step(layer, optimizer)
    groups, state = optimizer.param_groups, optimizer.state
    checkpoint = deepcopy(optimizer.state_dict())
    checkpoint["param_groups"][0]["lr"] = 0.0
    saved_group = checkpoint["param_groups"][1]
    if algorithm is None:
        del saved_group["algorithm"]
    else:
        saved_group["algorithm"] = algorithm

    with pytest.raises(ValueError, match="group 1"):
        optimizer.load_state_dict(checkpoint)

    assert optimizer.param_groups is groups
    assert optimizer.param_groups[0]["lr"] != 0.0
    assert optimizer.muon_optimizer.param_groups[0] is groups[0]
    assert optimizer.adamw_optimizer.param_groups[0] is groups[1]
    assert (
        optimizer.state
        is optimizer.muon_optimizer.state
        is optimizer.adamw_optimizer.state
        is state
    )
    return


def test_checkpoint_resumes_both_algorithms() -> None:
    layer = nn.Linear(3, 2)
    optimizer = _optimizer(layer)
    _step(layer, optimizer)

    resumed_layer = deepcopy(layer)
    resumed = _optimizer(resumed_layer)
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))
    _step(layer, optimizer)
    _step(resumed_layer, resumed)

    torch.testing.assert_close(
        resumed_layer.state_dict(), layer.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        resumed.state_dict()["state"], optimizer.state_dict()["state"], rtol=0, atol=0
    )
    return

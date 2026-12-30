"""CPU regressions for the Transformer Engine layer swap."""

import logging
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from gpu_aware.fp8 import Fp8Manager
from gpu_aware.session import Fp8Policy


@pytest.mark.parametrize("weight_grad", [False, True])
@pytest.mark.parametrize("bias_grad", [False, True])
def test_wrap_model_preserves_parameters(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    weight_grad: bool,
    bias_grad: bool,
) -> None:
    class FakeLinear(nn.Linear):
        def __init__(
            self,
            in_features: int,
            out_features: int,
            bias: bool = True,
            *,
            params_dtype: torch.dtype = torch.float32,
            device: torch.device | None = None,
        ) -> None:
            super().__init__(
                in_features, out_features, bias=bias, dtype=params_dtype, device=device
            )
            self.init_device = device

    te = ModuleType("transformer_engine")
    te.pytorch = ModuleType("transformer_engine.pytorch")
    te.pytorch.Linear = FakeLinear
    monkeypatch.setitem(sys.modules, "transformer_engine", te)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", te.pytorch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))

    manager = Fp8Manager(Mock())
    monkeypatch.setattr(manager, "_build_recipe", lambda policy, logger: object())
    model = nn.Sequential(
        nn.Linear(8, 8, dtype=torch.bfloat16, device="cpu"),
        nn.Sequential(
            nn.Linear(8, 8, dtype=torch.bfloat16, device="cpu"),
            nn.Linear(8, 8, bias=False, dtype=torch.bfloat16, device="cpu"),
        ),
    )
    model[0].requires_grad_(False)
    model[1][0].weight.requires_grad_(weight_grad)
    model[1][0].bias.requires_grad_(bias_grad)
    originals = {
        name: module for name, module in model.named_modules() if isinstance(module, nn.Linear)
    }

    with caplog.at_level(logging.INFO, logger="gpu_aware.fp8"):
        wrapped = manager.wrap_model(model, Fp8Policy())

    assert wrapped is model
    assert model._obuka_fp8_swap_count == len(originals)
    for name, old in originals.items():
        new = model.get_submodule(name)
        assert isinstance(new, FakeLinear)
        assert new.init_device == old.weight.device
        assert (new.bias is None) == (old.bias is None)
        for param_name, old_param in old.named_parameters():
            new_param = new.get_parameter(param_name)
            assert new_param.dtype == old_param.dtype
            assert new_param.device == old_param.device
            assert new_param.requires_grad == old_param.requires_grad
            torch.testing.assert_close(new_param, old_param, rtol=0, atol=0)
    assert "torch.bfloat16" in caplog.text

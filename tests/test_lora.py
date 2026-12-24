"""Tests for native and PEFT LoRA injection utilities."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.models.lora import (
    LoRALinear,
    extract_lora_state_dict,
    inject_lora,
    merge_lora,
)


class _TinyAttnBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.out_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x)))


@pytest.mark.unit
def test_lora_linear_merge_and_unmerge_equivalence() -> None:
    """Merged and unmerged outputs match exactly and preserve weights."""
    torch.manual_seed(333)
    base = nn.Linear(12, 8)
    lora = LoRALinear(base, r=4, alpha=8.0, dropout=0.0)
    with torch.no_grad():
        lora.lora_B.fill_(0.25)

    x = torch.randn(5, 12)
    out_unmerged = lora(x)
    lora.merge_weights()
    assert lora.merged is True
    # Second merge is a no-op.
    lora.merge_weights()
    out_merged = lora(x)
    assert torch.allclose(out_unmerged, out_merged, atol=1e-5)

    lora.unmerge_weights()
    assert lora.merged is False
    # Second unmerge is a no-op.
    lora.unmerge_weights()
    out_restored = lora(x)
    assert torch.allclose(out_unmerged, out_restored, atol=1e-5)


@pytest.mark.unit
def test_lora_linear_validates_args() -> None:
    """Invalid rank or dropout raises ValueError."""
    base = nn.Linear(4, 4)
    with pytest.raises(ValueError, match="rank"):
        LoRALinear(base, r=0)
    with pytest.raises(ValueError, match="dropout"):
        LoRALinear(base, r=2, dropout=1.0)


@pytest.mark.unit
def test_inject_merge_and_extract_native_lora() -> None:
    """Native LoRA replaces target layers, freezes base weights, and extracts state."""
    block = _TinyAttnBlock(dim=16)
    stats = inject_lora(
        block,
        target_modules=("q_proj", "v_proj"),
        r=4,
        alpha=8.0,
        dropout=0.0,
        backend="native",
    )
    assert stats["replaced_layers"] == 2
    assert isinstance(block.q_proj, LoRALinear)
    assert isinstance(block.v_proj, LoRALinear)
    assert isinstance(block.mlp, nn.Linear)
    assert block.mlp.weight.requires_grad is False
    assert stats["trainable_params"] < stats["total_params"]

    state = extract_lora_state_dict(block)
    assert len(state) == 4  # lora_A & lora_B for q_proj and v_proj
    assert merge_lora(block) == 2
    assert merge_lora(block) == 0


@pytest.mark.unit
def test_inject_lora_peft_backend_and_invalid_backend() -> None:
    """PEFT backend injects adapters cleanly; unknown backend raises ValueError."""
    block = _TinyAttnBlock(dim=16)
    stats = inject_lora(
        block,
        target_modules=("q_proj", "v_proj"),
        r=4,
        alpha=8.0,
        dropout=0.0,
        backend="peft",
    )
    assert stats["replaced_layers"] == 2
    assert 0 < stats["trainable_params"] < stats["total_params"]

    with pytest.raises(ValueError, match="Unsupported LoRA backend"):
        inject_lora(_TinyAttnBlock(), backend="invalid")

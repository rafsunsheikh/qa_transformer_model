"""Checks for the model classes defined in the notebook.

The classes are read straight from the notebook cells, so these tests check
the same code that the notebook runs. Run with: python -m pytest tests
"""
import json
import math
import pathlib

import pytest
import torch
import torch.nn as nn

NOTEBOOK = pathlib.Path(__file__).resolve().parent.parent / "q-a-transformer-model-from-scratch.ipynb"
CLASS_NAMES = ["MultiHeadAttention", "PositionWiseFeedForward", "PositionalEncoding", "EncoderLayer", "QATransformer"]


@pytest.fixture(scope="module")
def ns():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    namespace = {"torch": torch, "nn": nn, "math": math}
    for name in CLASS_NAMES:
        sources = ["".join(c["source"]) for c in cells
                   if c["cell_type"] == "code" and f"class {name}(" in "".join(c["source"])]
        assert len(sources) == 1, f"expected one cell defining {name}, found {len(sources)}"
        exec(sources[0], namespace)
    return namespace


def test_encoder_layer_uses_the_mask_it_is_given(ns):
    # The 2023 version read a global variable called attention_mask instead of
    # its own mask argument. Put a misleading global in place and check that the
    # layer still follows the mask passed to it.
    torch.manual_seed(0)
    layer = ns["EncoderLayer"](d_model=16, num_heads=2, d_ff=32, dropout=0.0).eval()
    x = torch.randn(1, 4, 16)
    hide_last = torch.tensor([1, 1, 1, 0]).view(1, 1, 1, 4).float()
    ns["attention_mask"] = torch.ones(1, 1, 1, 4)  # misleading global

    with torch.no_grad():
        changed = x.clone()
        changed[0, 3] = torch.randn(16) * 10
        out_a = layer(x, hide_last)
        out_b = layer(changed, hide_last)

    # Position 3 is masked out, so changing it must not change positions 0 to 2.
    assert torch.allclose(out_a[0, :3], out_b[0, :3], atol=1e-5), (
        "positions 0-2 changed when only the masked position 3 changed, "
        "so the layer is not using the mask it was given"
    )


def test_model_predicts_one_token_per_input_position(ns):
    model = ns["QATransformer"](vocab_size=50, d_model=16, num_heads=2, num_layers=2,
                                d_ff=32, max_seq_length=20, dropout=0.0).eval()
    ids = torch.randint(1, 50, (3, 7))
    mask = torch.ones(3, 1, 1, 7)
    with torch.no_grad():
        out = model(ids, mask)
    assert out.shape == (3, 7, 50)

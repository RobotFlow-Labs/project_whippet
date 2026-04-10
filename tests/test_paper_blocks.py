import torch

from anima_whippet.paper_blocks import C2fFCA, ContextAnchorAttention, FCABottleneck


def test_context_anchor_attention_preserves_shape():
    block = ContextAnchorAttention(32)
    x = torch.randn(2, 32, 16, 16)
    y = block(x)
    assert y.shape == x.shape


def test_fca_bottleneck_preserves_shape():
    block = FCABottleneck(32, 32)
    x = torch.randn(2, 32, 16, 16)
    y = block(x)
    assert y.shape == x.shape


def test_c2f_fca_preserves_shape():
    block = C2fFCA(64, repeats=2)
    x = torch.randn(1, 64, 20, 20)
    y = block(x)
    assert y.shape == x.shape

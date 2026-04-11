import torch

from anima_whippet.paper_blocks import (
    C2fFCA,
    ContextAnchorAttention,
    CrossConcatFusion,
    FCABottleneck,
    WIoULoss,
    XSmallHead,
    count_parameters,
    paper_block_summary,
)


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


def test_xsmall_head_output_shapes():
    head = XSmallHead(64, num_classes=10, reg_max=16)
    x = torch.randn(2, 64, 160, 160)
    cls_out, reg_out = head(x)
    assert cls_out.shape == (2, 10, 160, 160)
    assert reg_out.shape == (2, 4 * 16, 160, 160)


def test_cross_concat_fuses_levels():
    fusion = CrossConcatFusion(deep_ch=256, skip_ch=256, fine_ch=128, out_channels=256)
    deep = torch.randn(1, 256, 40, 40)
    skip = torch.randn(1, 256, 40, 40)
    fine = torch.randn(1, 128, 80, 80)
    out = fusion(deep, skip, fine)
    assert out.shape == (1, 256, 40, 40)


def test_wiouv3_loss_is_finite_and_nonneg():
    loss_fn = WIoULoss()
    pred = torch.tensor([[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]], requires_grad=True)
    target = torch.tensor([[0.0, 0.0, 2.0, 2.0], [1.5, 1.5, 3.5, 3.5]])
    loss = loss_fn(pred, target)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_wiouv3_zero_loss_on_perfect_match():
    loss_fn = WIoULoss()
    box = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    loss = loss_fn(box, box)
    assert loss.item() < 1e-4


def test_wiouv3_rejects_wrong_shape():
    loss_fn = WIoULoss()
    try:
        loss_fn(torch.zeros(4), torch.zeros(4))
    except ValueError:
        return
    raise AssertionError("expected ValueError for non-2D input")


def test_paper_block_summary_lists_all_blocks():
    names = {name for name, _ in paper_block_summary()}
    assert {"C2fFCA", "XSmallHead", "CrossConcatFusion", "WIoULoss"} <= names


def test_param_count_monotonic_with_repeats():
    a = count_parameters(C2fFCA(64, repeats=1))
    b = count_parameters(C2fFCA(64, repeats=3))
    assert b > a

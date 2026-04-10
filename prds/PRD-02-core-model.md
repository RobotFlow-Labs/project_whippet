# PRD-02: Core Model Architecture

> Module: WHIPPET | Priority: P0
> Depends on: PRD-01
> Status: ⬜ Not started

## Objective

Implement the paper-inspired FCA bottleneck and C2f-FCA building blocks, then map them
onto a YOLO26-compatible rebase plan.

## Context

EDNet modifies a YOLOv10 family detector with C2f-FCA blocks, an XSmall head, Cross
Concat Strategy, and WIoUv3 loss for improved tiny-object detection.
Paper reference: II.A, II.B, II.C and Table III.

## Acceptance Criteria

- [ ] FCA and C2f-FCA modules run on dummy tensors.
- [ ] A YOLO26 rebase YAML can be generated for `t`, `n`, `s`, and `m` scales.
- [ ] The code clearly distinguishes paper architecture from YOLO26 adaptation.
- [ ] Test: `pytest tests/test_paper_blocks.py tests/test_yolo26_rebase.py -q`

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_whippet/paper_blocks.py` | FCA and C2f-FCA modules | II.A | ~180 |
| `src/anima_whippet/yolo26_rebase.py` | YAML export and rebase notes | II.B | ~180 |
| `tests/test_paper_blocks.py` | Shape and forward tests | — | ~50 |
| `tests/test_yolo26_rebase.py` | YAML export tests | — | ~40 |

## Inputs

```text
feature_map: Tensor[B, C, H, W]
scale: {"t","n","s","m","b","l","x"}
num_classes: int
```

## Outputs

```text
refined_feature_map: Tensor[B, C, H, W]
yolo26_yaml: str
```

## Test Plan

```bash
python -m anima_whippet export-yolo26 --scale m --output /tmp/whippet-yolo26m.yaml
pytest tests/test_paper_blocks.py tests/test_yolo26_rebase.py -q
```

## References

- Paper: II.A Backbone Improvement
- Paper: II.B Neck Improvement
- Paper: II.C Loss Function Improvement
- Feeds into: PRD-03, PRD-04

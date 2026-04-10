# PRD-03: Inference Pipeline

> Module: WHIPPET | Priority: P0
> Depends on: PRD-02
> Status: ⬜ Not started

## Objective

Provide a minimal inference contract that can validate backend selection, asset lookup,
and model config export before full training integration lands.

## Context

The paper emphasizes edge deployment and exportable weights. Our first step is a stable
module CLI and predictable config generation, not a fake benchmark.
Paper reference: repo README export path and mobile deployment discussion.

## Acceptance Criteria

- [ ] CLI exposes `backend`, `verify-paper`, `check-assets`, and `export-yolo26`.
- [ ] Pretrained paper weights are represented in the asset manifest.
- [ ] Inference-facing code does not overclaim paper reproduction.
- [ ] Smoke command: `python -m anima_whippet verify-paper`

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_whippet/cli.py` | Operator CLI | repo README | ~130 |
| `src/anima_whippet/__main__.py` | CLI entrypoint | — | ~10 |
| `README.md` | Operator-facing commands | repo README | ~70 |

## Test Plan

```bash
python -m anima_whippet verify-paper
python -m anima_whippet check-assets
python -m anima_whippet export-yolo26 --scale n --output configs/models/whippet-yolo26n.yaml
```

## References

- Repo README: train / val / export usage
- Feeds into: PRD-04, PRD-05

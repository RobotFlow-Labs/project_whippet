# PRD-01: Foundation and Config

> Module: WHIPPET | Priority: P0
> Depends on: None
> Status: ⬜ Not started

## Objective

Create the base project contract for configuration, backend selection, asset discovery,
and dataset path resolution.

## Context

The paper is a YOLO-style detector trained on VisDrone with an explicit hardware and
training recipe. We need a clean foundation before model work starts.
Paper reference: III.A and III.B.

## Acceptance Criteria

- [ ] TOML config loading works for default, paper, and debug profiles.
- [ ] Backend resolution supports `mlx`, `cuda`, and `cpu`.
- [ ] Asset checks report found vs missing datasets and weights.
- [ ] Test: `pytest tests/test_config.py tests/test_device.py -q`

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_whippet/config.py` | Structured config loading | III.B | ~140 |
| `src/anima_whippet/assets.py` | Dataset and weight manifest helpers | III.A | ~140 |
| `configs/default.toml` | Base runtime config | III.B | ~50 |
| `configs/paper.toml` | Paper recipe overlay | III.B | ~40 |
| `tests/test_config.py` | Config tests | — | ~40 |

## Inputs

```text
config_path: Path
backend: str
dataset_root: Path
```

## Outputs

```text
WhippetConfig
DeviceInfo
AssetStatus[]
```

## Test Plan

```bash
python -m anima_whippet backend
python -m anima_whippet check-assets
pytest tests/test_config.py tests/test_device.py -q
```

## References

- Paper: III.A Dataset, III.B Model Training
- Feeds into: PRD-02, PRD-03

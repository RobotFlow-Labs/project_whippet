# PRD-04: Evaluation and Benchmarks

> Module: WHIPPET | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective

Reproduce a VisDrone benchmark and compare it against paper-reported EDNet numbers.

## Context

The public benchmark in the paper is VisDrone 2019-DET. That is the correct first
evaluation target before touching internal datasets.
Paper reference: III.A, Table II, Table III.

## Acceptance Criteria

- [ ] VisDrone dataset path is resolved locally.
- [ ] A reproducible validation recipe is documented.
- [ ] Results are compared against paper-reported mAP values with explicit deltas.
- [ ] Output report documents whether drift comes from rebase, dataset path issues, or
      implementation mismatch.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `scripts/run_visdrone_eval.sh` | Evaluation entrypoint | III.A | ~40 |
| `reports/visdrone_baseline.md` | Benchmark report | Table II | ~80 |
| `tests/test_eval_contract.py` | Eval config checks | — | ~30 |

## Test Plan

```bash
python -m anima_whippet check-assets
bash scripts/run_visdrone_eval.sh
```

## References

- Paper: Table II
- Paper: Table III
- Feeds into: PRD-07

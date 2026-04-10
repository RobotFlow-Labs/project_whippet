# PRD-07: Production Hardening

> Module: WHIPPET | Priority: P2
> Depends on: PRD-04, PRD-05, PRD-06
> Status: ⬜ Not started

## Objective

Add benchmark reporting, export discipline, observability, and release hygiene so
WHIPPET can move from research scaffold to deployable module.

## Context

The paper reports CoreML-oriented deployment and mobile latency. Production hardening
extends that into ANIMA's export and monitoring expectations.

## Acceptance Criteria

- [ ] Export targets are documented and scripted.
- [ ] Error paths degrade gracefully.
- [ ] Benchmark and training reports are written to disk.
- [ ] Release checklist exists.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `scripts/export_models.sh` | Export pipeline | mobile/export adaptation | ~60 |
| `TRAINING_REPORT.md` | Benchmark and drift report | Table II | ~100 |
| `docs/release_checklist.md` | Release gating | ANIMA adaptation | ~40 |

## Test Plan

```bash
bash scripts/export_models.sh
python -m anima_whippet verify-paper
```

## References

- Paper: mobile deployment discussion
- Depends on: PRD-04, PRD-05, PRD-06

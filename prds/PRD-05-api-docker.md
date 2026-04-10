# PRD-05: API and Docker Serving

> Module: WHIPPET | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective

Expose WHIPPET as a service with stable health checks and a container image suitable
for ANIMA stack composition.

## Context

The paper is edge-focused, but ANIMA needs a service contract for internal orchestration.
This phase wraps the model rather than changing it.

## Acceptance Criteria

- [ ] `/health` and `/ready` endpoints exist.
- [ ] Container builds from the project root.
- [ ] Docker compose can start the service locally.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_whippet/api.py` | FastAPI app | deployment adaptation | ~120 |
| `docker/Dockerfile` | Runtime image | deployment adaptation | ~40 |
| `docker/docker-compose.yml` | Local orchestration | deployment adaptation | ~30 |

## Test Plan

```bash
docker compose -f docker/docker-compose.yml up --build
curl localhost:8080/health
```

## References

- Depends on: PRD-03
- Feeds into: PRD-06, PRD-07

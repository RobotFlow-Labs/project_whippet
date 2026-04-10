# WHIPPET — Master PRD

> Module: WHIPPET
> Paper: EDNet: Edge-Optimized Small Target Detection in UAV Imagery
> Status: Initial implementation scaffold complete

## Objective

Build a production-oriented ANIMA module that starts from the EDNet paper, preserves
the paper's useful architectural ideas for tiny UAV targets, and rebases them onto a
YOLO26-centered training and deployment stack for Shenzhen demo use.

## Verification Verdict

**Proceed with caveats.**

- The paper is real and corresponds to arXiv `2501.05885`, first posted on
  `2025-01-10`.
- The upstream repository exists and includes code, pretrained weights, and a
  VisDrone dataset config.
- The paper's metrics are internally consistent with the public repo tables.
- Independent reproduction evidence is limited. Treat all paper metrics as
  plausible-but-unverified until we run our own benchmark.

## Critical Corrections

1. The module metadata originally labeled the paper as a 2026 work. That is wrong.
   The correct arXiv date is 2025-01-10.
2. EDNet is a YOLOv10-based method. YOLO26 is our mandatory ANIMA rebase target,
   not the source architecture used by the authors.
3. The published experiments are on VisDrone. UAVDT and the internal 1.8M UAV
   dataset are adaptation datasets for our stack, not the core reported benchmark.

## What We Take

- XSmall detection head for P2-level tiny-object sensitivity.
- Cross Concat Strategy for richer fusion between deep context and high-resolution
  feature maps.
- C2f-FCA blocks and FCA bottleneck ideas for low-cost context attention.
- Edge deployment mindset with CoreML and exportable model artifacts.

## What We Skip

- Pretending the original training recipe already matches YOLO26 semantics.
- Direct reliance on the upstream forked training package as our long-term runtime.
- Any unsupported claim that mobile benchmarks transfer directly to our hardware.

## What We Adapt

- Rebase the detector contract to YOLO26 model loading and training entrypoints.
- Add dual backend awareness: `mlx`, `cuda`, and `cpu`.
- Use VisDrone as the first external benchmark, then pivot to internal UAV data.
- Keep export and deployment targets aligned with ANIMA ROS2 and Docker contracts.

## Build Phases

### Phase 0 — Verification

- Paper, repo, dataset, metrics, and asset verification.
- Produce `ASSETS.md`, `prds/`, and `tasks/`.

### Phase 1 — Foundation

- Config system, backend detection, asset resolver, model spec export.
- Paper-inspired FCA blocks with smoke tests.

### Phase 2 — YOLO26 Rebase

- Register EDNet-style modules against YOLO26.
- Export trainable YOLO26-compatible YAML variants.
- Validate dummy forward passes and config loading.

### Phase 3 — Reproduction

- Train or finetune on VisDrone first.
- Compare against paper tables and quantify drift.

### Phase 4 — ANIMA Integration

- Add ROS2 node, API surface, Docker service, and deployment artifacts.

## Success Criteria

- Repo contains a paper-grounded implementation plan, not placeholders.
- Initial code can verify backend selection, asset state, and model config export.
- Paper-inspired FCA blocks pass unit tests.
- YOLO26 rebase configs are generated deterministically.
- Remaining blockers are explicit rather than hidden.

## Current Blockers

- No confirmed local git repository exists for this module, so push-to-main is
  currently blocked.
- YOLO26 package artifacts are documented by Ultralytics docs, but exact integration
  semantics need runtime validation in the target environment.
- UAVDT and internal mega-UAV dataset paths are not yet confirmed.

## Linked Build Suite

- Asset manifest: [ASSETS.md](/Users/ilessio/Development/AIFLOWLABS/projects/anima-modules/april_03_2026/wave-10/project_whippet/ASSETS.md)
- PRD index: [prds/README.md](/Users/ilessio/Development/AIFLOWLABS/projects/anima-modules/april_03_2026/wave-10/project_whippet/prds/README.md)
- Task index: [tasks/INDEX.md](/Users/ilessio/Development/AIFLOWLABS/projects/anima-modules/april_03_2026/wave-10/project_whippet/tasks/INDEX.md)

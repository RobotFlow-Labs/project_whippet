# WHIPPET — Execution Ledger

Resume rule: read this file completely before writing code.

## 1. Working Rules

- Work only inside `project_whippet/`.
- Prefix every commit with `[WHIPPET]`.
- Stage only WHIPPET files.
- Do not start dataset downloads until the download gate is explicitly opened.
- Keep paper facts separate from ANIMA rebase requirements.
- Treat YOLO26 as mandatory for production, not as the source paper backbone.

## 2. Paper Identity

- Title: EDNet: Edge-Optimized Small Target Detection in UAV Imagery
- ArXiv: https://arxiv.org/abs/2501.05885
- Correct arXiv date: 2025-01-10
- Local metadata date that needs correction everywhere: 2026-04-10
- Upstream repo: https://github.com/zsniko/EDNet
- Compute class: GPU-NEED
- Verification status: PROCEED-WITH-CAVEATS

## 3. Verification Findings

### Confirmed

- The paper is real and the local PDF matches arXiv `2501.05885`.
- The upstream repo exists and contains code, pretrained weights, CoreML exports,
  and a VisDrone dataset YAML.
- The paper and repo align on the main claims:
  - YOLOv10-derived architecture.
  - XSmall head.
  - Cross Concat Strategy.
  - C2f-FCA blocks.
  - WIoUv3 loss.
- The shared dataset volume already contains `wave10_staging/visdrone`.

### Red Flags / Caveats

- The module metadata originally claimed the paper date was 2026-04-10. That is
  incorrect and has been corrected in planning docs.
- The paper is not a YOLO26 paper. Rebase work is ours.
- Public third-party reproduction evidence is limited. OpenAlex shows citations,
  but not a strong reproduction ecosystem.
- Local git is absent, so commit/push operations are blocked until a repository is
  initialized or attached.

### CTO Review Notes

- No kill condition found.
- Do not represent YOLO26 support as reproduced from the paper.
- Keep benchmark claims tagged as `paper-reported` until we reproduce them.

## 4. Datasets

### Confirmed on shared volume

- `/Volumes/AIFlowDev/RobotFlowLabs/datasets/wave10_staging/visdrone`

### Not yet confirmed locally

- UAVDT
- DroneVehicle
- SeaDronesSee
- Internal 1.8M mega-UAV dataset canonical path for WHIPPET

### Download Gate

- Script exists at `scripts/download_data.sh`.
- Default behavior is inspection only. No download occurs unless an explicit gate
  environment variable is set.

## 5. Active Backlog

- [x] Read paper end-to-end enough to extract architecture, datasets, training
      recipe, hardware, and benchmark tables
- [x] Verify upstream repo exists and inspect its public contents
- [x] Verify paper metrics are plausible against the public repo
- [ ] Run the upstream code locally end-to-end
- [ ] Confirm UAVDT and internal mega-UAV dataset paths
- [x] Rewrite top-level docs with corrected verification status
- [x] Generate `ASSETS.md`
- [x] Generate full `prds/` suite
- [x] Generate full `tasks/` suite
- [x] Implement Phase 1 initial code scaffold
- [x] Implement XSmallHead, CrossConcatFusion, WIoUv3 loss (2026-04-11)
- [x] Register custom EDNet blocks into actual YOLO26 runtime (2026-04-11)
- [x] Build training entrypoint with plan/run split + dry-run (2026-04-11)
- [x] FastAPI serve layer with /health /ready /info /predict (2026-04-11)
- [x] Dual Dockerfiles (cuda, mlx) + docker-compose.serve.yml (2026-04-11)
- [x] ROS2 detection node scaffold with pure-Python test shim (2026-04-11)
- [x] anima_module.yaml manifest (2026-04-11)
- [ ] Reproduce VisDrone baseline — BLOCKED on NIGHTHAWK GPU hold
- [ ] Rebase training to internal mega-UAV dataset
- [ ] TensorRT fp16 / fp32 export
- [ ] Push checkpoints to HuggingFace

## 6. Immediate Next Actions

1. Validate the installed Ultralytics runtime against the YOLO26 documentation and
   confirm model artifact names on the target machine.
2. Run a minimal training or validation smoke test against VisDrone once paths are
   wired.
3. Implement the real YOLO26 custom-module registration path for `C2fFCA`.
4. Add API, ROS2, and container integration after the model contract is stable.

## 7. Session Log

| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | Codex / WHIPPET | Verified paper and repo with caveats, corrected date mismatch, generated full PRD/task suite, implemented initial code scaffold for backend, assets, paper blocks, and YOLO26 rebase export | Validate runtime against actual YOLO26 install and run VisDrone smoke tests |
| 2026-04-11 | Claude Opus 4.6 / WHIPPET | Built full solution (no training — NIGHTHAWK GPU hold): server-aware asset resolver, XSmallHead+CrossConcat+WIoUv3, YOLO26 runtime module registration, training entrypoint with plan/run split and --dry-run, FastAPI serve layer with /health /ready /info /predict, dual CUDA+MLX Dockerfiles, docker-compose.serve.yml, ROS2 detection node, anima_module.yaml manifest. 36 tests passing. 5 commits. | Wait for NIGHTHAWK DONE.flag, then run VisDrone reproduction on GPU 0 or 1 |

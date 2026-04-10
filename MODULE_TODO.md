# WHIPPET — Build TODO

## Verification

- [x] Read the paper and extract architecture, datasets, training recipe, and metrics
- [x] Verify the upstream repo exists and is populated
- [x] Confirm the paper is YOLOv10-based, not YOLO26-based
- [x] Confirm VisDrone is the core public benchmark
- [ ] Run upstream training or validation locally
- [ ] Confirm exact local paths for UAVDT and the internal mega-UAV corpus

## Documentation

- [x] Rewrite the master PRD with real verification status
- [x] Create `ASSETS.md`
- [x] Create `prds/` with 7 ANIMA PRDs
- [x] Create `tasks/` with granular task files
- [x] Update README to reflect the real state of the project

## Initial Code

- [x] Add robust backend resolution for `mlx`, `cuda`, and `cpu`
- [x] Add structured config loading from TOML
- [x] Add paper facts and verification helpers
- [x] Add dataset and weight manifest helpers
- [x] Add paper-inspired FCA and C2f-FCA blocks
- [x] Add YOLO26 rebase YAML export scaffold
- [x] Add CLI entrypoints for verification and export tasks
- [x] Add unit tests for the initial scaffold

## Model Work

- [ ] Register `C2fFCA` and XSmall-head-friendly configs in the actual YOLO26 runtime
- [ ] Validate generated YAML against installed Ultralytics APIs
- [ ] Load paper pretrained weights where feasible
- [ ] Benchmark paper-style config on VisDrone
- [ ] Quantify drift versus paper-reported mAP

## Production Work

- [ ] Add FastAPI serving interface
- [ ] Add ROS2 node
- [ ] Add Docker runtime and health checks
- [ ] Add export flow for ONNX / TensorRT / CoreML where applicable
- [ ] Wire simulator integration

## Blockers

- [ ] No local git repository or remote exists, so push-to-main cannot be completed yet
- [ ] YOLO26 runtime behavior needs validation on the target machine

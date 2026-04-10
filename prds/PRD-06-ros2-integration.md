# PRD-06: ROS2 Integration

> Module: WHIPPET | Priority: P1
> Depends on: PRD-05
> Status: ⬜ Not started

## Objective

Publish WHIPPET detections into the ANIMA ROS2 graph with clean topic contracts.

## Context

The Shenzhen deployment path requires ROS2 compatibility. This is an ANIMA integration
step, not part of the original paper.

## Acceptance Criteria

- [ ] A ROS2 node wrapper exists.
- [ ] Input image topic and output detection topic are documented.
- [ ] Launch file starts the node with configurable backend.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `ros2/whippet_node.py` | ROS2 node | ANIMA adaptation | ~140 |
| `ros2/whippet.launch.py` | Launch file | ANIMA adaptation | ~40 |
| `docs/ros2_topics.md` | Topic contract | ANIMA adaptation | ~40 |

## Test Plan

```bash
ros2 launch whippet.launch.py
ros2 topic list
```

## References

- Depends on: PRD-05
- Feeds into: PRD-07

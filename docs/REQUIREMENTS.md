# System Requirements Specification

This document defines the normative functional, numerical, determinism, resource, and failure-handling requirements for `vio-core` across milestones `v0.1.0` through `v1.0.0`.

## 1. Functional Requirements (`REQ-001`..`REQ-012`)

| ID | Subsystem | Normative Requirement |
| --- | --- | --- |
| `REQ-001` | `vio-math` | Provide fixed-size stack matrices, damped Cholesky/QR solvers, and `SO(3)`, `SE(3)`, and `Sim(3)` Lie group exponential, logarithmic, adjoint, and right/left Jacobian operators with zero external runtime crates. |
| `REQ-002` | `vio-camera` | Support pinhole, Kannala-Brandt equidistant, and double-sphere omnidirectional camera models with radial-tangential distortion, unprojection rays, and analytical projection Jacobians. |
| `REQ-003` | `vio-camera` | Support calibrated stereo rectification, epipolar residual constraints, and online spatial/temporal camera-IMU extrinsic calibration offsets. |
| `REQ-004` | `vio-imu` | Implement Forster on-manifold `SO(3)` IMU pre-integration between keyframes with first-order gyroscope/accelerometer bias Jacobians and discrete-time covariance propagation. |
| `REQ-005` | `vio-frontend` | Execute grid-uniform FAST corner detection, pyramidal Lucas-Kanade (KLT) optical flow, deterministic 2-point/5-point RANSAC outlier gating, and parallax-aware keyframe selection. |
| `REQ-006` | `vio-backend` | Optimize a fixed-capacity sliding window of 15-DoF navigation states and inverse-depth landmarks via Levenberg-Marquardt, Huber/Cauchy robust kernels, and Schur-complement landmark elimination. |
| `REQ-007` | `vio-backend` | Marginalize exiting keyframes and dropped landmarks into a dense prior factor using First-Estimates Jacobians (FEJ) so the 4-DoF global yaw and position nullspace remains uncorrupted. |
| `REQ-008` | `vio-backend` | Provide visual-inertial initialization covering stationary bias/gravity alignment and dynamic gyroscope-bias, gravity-direction, velocity, and metric-scale recovery. |
| `REQ-009` | `vio-loop` | Extract binary BRIEF/ORB descriptors, query a hierarchical binary vocabulary tree for place recognition, and solve 7-DoF `Sim(3)` pose-graph loop closure after geometric verification. |
| `REQ-010` | `vio-ffi` | Expose a stable, zero-copy `repr(C)` C-ABI surface with explicit error codes, null/alignment checks, and catch-unwind panic isolation at every foreign entry point. |
| `REQ-011` | `vio-cli` | Provide deterministic EuRoC MAV and TUM-VI dataset loaders, offline trajectory replay, `SE(3)`/`Sim(3)` Umeyama alignment, and ATE/RPE evaluation reports in CSV and JSON formats. |
| `REQ-012` | `vio-viz` | Provide an optional WASM/WebGPU 3D trajectory studio rendering live camera frustums, sparse landmark point clouds, keyframe covisibility edges, and covariance ellipsoids. |

## 2. Explicit Non-Goals

- **Dense surface reconstruction:** Multi-view stereo meshes, TSDF voxel fusion, and neural radiance or Gaussian splatting pipelines are out of scope.
- **Learned runtime inference:** Neural feature detectors, learned optical flow, and ONNX/GPU inference dependencies are excluded from the estimation pipeline.
- **External C++/BLAS/LAPACK coupling:** Linking Eigen, Ceres, GTSAM, OpenCV, SuiteSparse, or system BLAS/LAPACK libraries is prohibited across all workspace crates.
- **Tightly coupled GNSS/magnetometer fusion:** Core crates estimate local metric visual-inertial odometry and loop-closed trajectories in a gravity-aligned frame without global geodetic filtering.

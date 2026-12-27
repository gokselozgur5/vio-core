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

## 3. Numerical, Determinism, and Resource Requirements (`REQ-013`..`REQ-022`)

| ID | Category | Normative Requirement |
| --- | --- | --- |
| `REQ-013` | Precision | Default estimation math executes in IEEE-754 `f64` while manifold and camera primitives remain generic over a sealed `Scalar` trait (`f32`/`f64`). |
| `REQ-014` | Small-Angle Stability | The `SO(3)` `Exp` and `Log` must switch to fourth-order Taylor expansions below $`\theta < 10^{-7}\text{ rad}`$, and the right/left Jacobians and their inverses below $`\theta < 2^{-5}\text{ rad}`$, with zero division-by-zero branches. The `Sim3` translation map, used by its `Exp` and `Log`, has two independent series switches for a nonzero log scale $`\sigma`$. The angle series must be used for a rotation angle $`\theta \le 10^{-3}\text{ rad}`$, whatever $`\sigma`$ is. The integrals over the log scale, $`\int_0^1 t^n e^{\sigma t}\,dt`$, must use their own series for a magnitude $`\lvert\sigma\rvert < 10^{-3}`$, whatever $`\theta`$ is. At $`\sigma = 0`$ the map is the `SO(3)` left Jacobian, with the $`2^{-5}\text{ rad}`$ threshold. |
| `REQ-015` | Jacobian Accuracy | Every analytical Jacobian across `vio-math`, `vio-camera`, `vio-imu`, and `vio-backend` must match central finite differences within $`\Vert J_{\text{analytic}} - J_{\text{fd}}\Vert _\infty < 10^{-6}`$. |
| `REQ-016` | Manifold Projection | `f64` rotation states must satisfy $`\Vert R^\top R - I\Vert _F < 10^{-12}`$ and $`\det(R) > 0`$; `So3::compose` applies one Newton correction step, $`R - \tfrac{1}{2} R (R^\top R - I)`$, to every product through `reorthonormalize`, with no drift threshold. |
| `REQ-017` | PSD Conditioning | Pre-integration covariances and marginalized prior Hessians must enforce $`P \leftarrow \frac{1}{2}(P + P^\top)`$ and clamp negative eigenvalues ($`\lambda < 0`$) to zero. The pre-integration covariance is clamped once at the end of each integration call, and negative eigenvalues of at most 16 machine epsilons of the scalar type times the largest entry magnitude may remain. |
| `REQ-018` | Determinism | Ambient OS entropy, `HashMap` randomized hashing, and non-deterministic thread reductions are prohibited; RANSAC uses explicit `XorShift64` seeds and BTree/sorted IDs. |
| `REQ-019` | Memory Safety | Pure-Rust estimation crates (`vio-math`, `vio-camera`, `vio-imu`, `vio-frontend`, `vio-backend`, `vio-loop`) enforce `#![forbid(unsafe_code)]`. |
| `REQ-020` | Zero-Allocation Hot Path | Steady-state `v1.0.0` frame tracking, IMU integration, and sliding-window optimization operate inside pre-allocated workspace arenas with zero heap allocations per frame. |
| `REQ-021` | Latency & Footprint | Single-thread `752x480` stereo + `200 Hz` IMU processing targets `< 5.0 ms` front-end tracking, `< 10.0 ms` sliding-window solve (10 keyframes, 150 landmarks), and `< 16 MiB` steady-state RAM. |
| `REQ-022` | Error Discipline | Libraries return typed `Result<T, VioError>` values for non-finite inputs, singular systems, or invalid parameters and never panic on malformed sensor packets. |

## 4. Failure-Mode & Recovery Rules

| Fault Condition | Detection Threshold | Mandatory Estimator Response |
| --- | --- | --- |
| Non-finite or saturated IMU sample | `NaN`/`Inf`, $`\Delta t \le 0`$, $`\Vert \omega\Vert  > 35\text{ rad/s}`$, or $`\Vert a\Vert  > 160\text{ m/s}^2`$ | Reject or clamp sample, inflate pre-integration noise covariance, and return `VioError::NonMonotonicTimestamp` if timestamps regress. |
| Pure rotation / zero-parallax motion | Median tracked ray parallax `< 0.5 deg` across candidate keyframe | Suppress new landmark triangulation, retain non-keyframe visual tracks, and marginalize oldest non-anchor frame instead of corrupting scale. |
| Visual tracking starvation | Tracked inlier count `< 12` for more than `0.5 s` | Transition to short-horizon IMU dead-reckoning, freeze marginalization prior updates, and trigger visual-inertial re-initialization once features recover. |
| Singular or indefinite normal equations | Cholesky diagonal pivot $`\le 10^{-12}`$ during LM iteration | Escalate Levenberg-Marquardt damping $`\lambda \leftarrow 10\lambda`$ up to 5 retries; if still singular, discard step and preserve last valid manifold state. |

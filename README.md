# vio-core

Deterministic, zero-dependency Visual-Inertial Odometry (VIO), `SE(3)` Lie algebra, and sliding-window factor-graph optimization engine in Rust.

`vio-core` targets GNSS-denied monocular and stereo state estimation where reproducible floating-point execution, bounded memory layout, and auditable analytical Jacobians take priority over opaque external solvers.

The core mathematical, camera, inertial, front-end, and optimization crates are specified with zero external C++, BLAS, LAPACK, or runtime crate dependencies.

> [!NOTE]
> This repository currently defines the pre-implementation system architecture, manifold formulation, and verification invariants.
> Workspace crates listed below are planned specification targets tracked across milestones `v0.1.0` through `v0.4.0`.

## Planned Workspace Crates

| Crate | Layer | Planned Responsibility | External Runtime Deps |
| --- | --- | --- | --- |
| `vio-math` | Manifold & Linear Algebra | Fixed-size matrices, Cholesky/QR factorization, `SO(3)`/`SE(3)` exponential-logarithmic maps, right/left Jacobians | None (`no_std` core) |
| `vio-camera` | Sensor Geometry | Pinhole and Kannala-Brandt equidistant projection/unprojection, radial-tangential distortion, stereo rectification, projection Jacobians | None (`no_std` core) |
| `vio-imu` | Inertial Kinematics | Forster on-manifold `SO(3)` IMU pre-integration, first-order gyro/accel bias Jacobians, discrete noise covariance propagation | None (`no_std` core) |
| `vio-frontend` | Visual Tracking | Grid-uniform FAST corner detection, pyramidal Lucas-Kanade (KLT) optical flow, deterministic RANSAC outlier gating, keyframe selection | None |
| `vio-backend` | Factor-Graph Solver | Sliding-window nonlinear least-squares (Levenberg-Marquardt), robust M-estimators, Schur-complement landmark elimination, FEJ marginalization | None |
| `vio-ffi` | Systems Integration | Zero-copy `repr(C)` C-ABI surface with explicit panic/bounds guards for embedded flight controllers and C/C++ robotics stacks | None |
| `vio-cli` | Offline Evaluation | Deterministic dataset replay, EuRoC/TUM-VI trajectory runner, ATE/RPE drift evaluator, and CSV/JSON diagnostic output | `std` only |

All pure-Rust library crates (`vio-math`, `vio-camera`, `vio-imu`, `vio-frontend`, `vio-backend`) enforce `#![forbid(unsafe_code)]`; `unsafe` is confined strictly to the `vio-ffi` C-ABI boundary.

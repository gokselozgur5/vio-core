# Milestone Roadmap (`v0.1.0`..`v1.0.0`)

`vio-core` progresses from foundational `no_std` manifold math to a hardened `v1.0.0` stereo/loop-closing visual-inertial engine across eight sequential milestones.

## 1. Core Estimation & Systems Foundation (`v0.1.0`..`v0.4.0`)

| Milestone | Target Crates | Deliverables & Scope | Definition of Done (Exit Criteria) |
| --- | --- | --- | --- |
| `v0.1.0` Manifold & Camera Foundations | `vio-math`, `vio-camera` | Fixed-size dense matrices, damped Cholesky/QR, `SO(3)`/`SE(3)` Lie groups, pinhole & Kannala-Brandt equidistant projection, radial-tangential distortion, and analytical Jacobians. | `no_std` check passes; zero external runtime deps; all manifold and camera Jacobians match central finite differences (`< 1e-6`) across $`\theta \to 0`$ and $`\theta \to \pi`$. |
| `v0.2.0` Visual Front-End & IMU Pre-Integration | `vio-imu`, `vio-frontend` | Forster on-manifold `SO(3)` pre-integration, first-order gyro/accel bias Jacobians, discrete noise covariance propagation, grid-uniform FAST, pyramidal KLT, and seeded RANSAC. | Bias-relinearized $`(\Delta R, \Delta v, \Delta p)`$ verified against full re-integration; synthetic outlier-contaminated optical-flow sequences track deterministically with fixed `XorShift64` seed. |
| `v0.3.0` Sliding-Window Factor-Graph Solver | `vio-backend` | 15-DoF navigation states, inverse-depth visual factors, IMU factors, Huber/Cauchy loss, Schur landmark elimination, Levenberg-Marquardt loop, stationary/dynamic initialization, and FEJ marginalization. | Closed-loop synthetic VIO trajectories converge cleanly; marginalized prior Hessian stays PSD and preserves the 4-DoF global yaw/translation unobservable nullspace ($`\lambda_{1..4}/\lambda_5 < 10^{-9}`$). |
| `v0.4.0` Trajectory Benchmarks & C-ABI | `vio-ffi`, `vio-cli` | Zero-copy `repr(C)` C-ABI handle lifecycle with panic guards, synthetic & inertial-visual trajectory runner, `SE(3)` Umeyama alignment, and CSV/JSON ATE & RPE evaluators. | Bitwise-identical trajectory checksums across repeated runs; C header layout/alignment assertions and null/bounds safety tests pass with zero undefined behavior. |

## 2. Multi-Sensor Expansion, Loop Closure, Tooling & Release (`v0.5.0`..`v1.0.0`)

| Milestone | Target Crates | Deliverables & Scope | Definition of Done (Exit Criteria) |
| --- | --- | --- | --- |
| `v0.5.0` Stereo, Fisheye & Online Extrinsic Calibration | `vio-camera`, `vio-frontend`, `vio-backend` | Calibrated stereo epipolar factors, double-sphere & omnidirectional camera models, cross-camera KLT matching, and online spatial ($`T_{bc}`$) & temporal ($`t_d`$) camera-IMU calibration. | Direct metric scale recovery without motion-excitation ambiguity; perturbed extrinsic/time-offset parameters converge back to ground truth with analytical Jacobians `< 1e-6`. |
| `v0.6.0` Binary Vocabulary & Sim(3) Pose-Graph Loop Closure | `vio-math`, `vio-loop` | `Sim(3)` Lie group primitives, rotated BRIEF/ORB binary descriptors, hierarchical binary vocabulary tree, geometric verification gate, and 7-DoF `Sim(3)` pose-graph optimization. | Zero false-positive loop merges on repetitive visual patterns; accumulated long-horizon drift collapses after loop closure while maintaining local sliding-window real-time continuity. |
| `v0.7.0` Dataset Suite & WebGPU 3D Trajectory Studio | `vio-cli`, `vio-viz` | Native EuRoC MAV and TUM-VI dataset parsers, batch ATE/RPE benchmark reports, and WASM/WebGPU 3D trajectory studio rendering camera frustums, sparse point clouds, and covisibility graphs. | Deterministic offline benchmark regression reports generated via CLI; interactive 60 FPS WebGPU trajectory and landmark playback verified from exported diagnostic streams. |
| `v1.0.0` Production Hardening, SIMD Kernels & Certification | All workspace crates | Pre-allocated arena memory verification (zero steady-state heap allocations), portable/arch-gated SIMD image-patch KLT/FAST kernels, fuzzing & stress suites, and frozen `1.0` C-ABI contract. | Zero allocations on steady-state frame/solve hot path; `< 5 ms` front-end and `< 10 ms` solver latency budgets met; zero panics across malformed-input fuzzing and ABI certification gates. |

## 3. Milestone Closure Policy

- A milestone tag (`vX.Y.Z`) is sealed only when every issue assigned to that milestone is closed, workspace CI gates pass with zero warnings, and no open `priority:p0` or `priority:p1` defects remain against merged crates.
- Public trait breaking changes are permitted only prior to `v1.0.0` and must update `docs/ARCHITECTURE.md` and `docs/VERIFICATION.md` in the same pull request.

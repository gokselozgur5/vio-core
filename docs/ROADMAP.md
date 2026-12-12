# Milestone Roadmap (`v0.1.0`..`v1.0.0`)

`vio-core` progresses from foundational `no_std` manifold math to a hardened `v1.0.0` stereo/loop-closing visual-inertial engine across eight sequential milestones.

## 1. Core Estimation & Systems Foundation (`v0.1.0`..`v0.4.0`)

| Milestone | Target Crates | Deliverables & Scope | Definition of Done (Exit Criteria) |
| --- | --- | --- | --- |
| `v0.1.0` Manifold & Camera Foundations | `vio-math`, `vio-camera` | Fixed-size dense matrices, damped Cholesky/QR, `SO(3)`/`SE(3)` Lie groups, pinhole & Kannala-Brandt equidistant projection, radial-tangential distortion, and analytical Jacobians. | `no_std` check passes; zero external runtime deps; all manifold and camera Jacobians match central finite differences (`< 1e-6`) across $\theta \to 0$ and $\theta \to \pi$. |
| `v0.2.0` Visual Front-End & IMU Pre-Integration | `vio-imu`, `vio-frontend` | Forster on-manifold `SO(3)` pre-integration, first-order gyro/accel bias Jacobians, discrete noise covariance propagation, grid-uniform FAST, pyramidal KLT, and seeded RANSAC. | Bias-relinearized $(\Delta R, \Delta v, \Delta p)$ verified against full re-integration; synthetic outlier-contaminated optical-flow sequences track deterministically with fixed `XorShift64` seed. |
| `v0.3.0` Sliding-Window Factor-Graph Solver | `vio-backend` | 15-DoF navigation states, inverse-depth visual factors, IMU factors, Huber/Cauchy loss, Schur landmark elimination, Levenberg-Marquardt loop, stationary/dynamic initialization, and FEJ marginalization. | Closed-loop synthetic VIO trajectories converge cleanly; marginalized prior Hessian stays PSD and preserves the 4-DoF global yaw/translation unobservable nullspace ($\lambda_{1..4}/\lambda_5 < 10^{-9}$). |
| `v0.4.0` Trajectory Benchmarks & C-ABI | `vio-ffi`, `vio-cli` | Zero-copy `repr(C)` C-ABI handle lifecycle with panic guards, synthetic & inertial-visual trajectory runner, `SE(3)` Umeyama alignment, and CSV/JSON ATE & RPE evaluators. | Bitwise-identical trajectory checksums across repeated runs; C header layout/alignment assertions and null/bounds safety tests pass with zero undefined behavior. |

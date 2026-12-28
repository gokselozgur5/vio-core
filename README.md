# vio-core

Deterministic, zero-dependency Visual-Inertial Odometry (VIO), `SE(3)` Lie algebra, and sliding-window factor-graph optimization engine in Rust.

`vio-core` targets GNSS-denied monocular and stereo state estimation where reproducible floating-point execution, bounded memory layout, and auditable analytical Jacobians take priority over opaque external solvers.

The core mathematical, camera, inertial, front-end, and optimization crates have zero external C++, BLAS, LAPACK, or runtime crate dependencies.

## Status

The workspace crates exist as libraries with their own tests, but they are not yet joined into one estimator.

- **Runs today:** `vio-cli replay` integrates IMU samples and writes one pose per frame timestamp. Image pixels are validated but do not affect the pose. `vio-cli evaluate` compares two trajectory files and writes ATE and RPE as CSV or JSON.
- **Does not run yet:** the estimator loop from images and inertial samples to a corrected pose ([#253](https://github.com/gokselozgur5/vio-core/issues/253)).

## Quick Start

Run the tests:

```sh
cargo test --locked --workspace
```

Replay a short trace. It is read from standard input, one record per line:

- `imu T WX WY WZ AX AY AZ`: time in ns, angular rate in rad/s, specific force in m/s².
- `frame T WIDTH HEIGHT PIXEL...`: time in ns, then decimal grayscale bytes in row order.

```sh
cargo run --locked -p vio-cli -- replay <<'END' | tee trajectory.csv
frame 0 1 1 0
imu 0 0 0 1.5707963267948966 2 0 9.81
frame 500000000 1 1 1
frame 1000000000 1 1 2
imu 1000000000 0 0 1.5707963267948966 3 0 9.81
frame 1000000000 1 1 3
frame 2000000000 1 1 4
imu 2000000000 1 0 -1.5707963267948966 0 0 9.81
END
```

The output is CSV: the timestamp, the position in meters and the row-major body-to-world rotation matrix.
Replay starts at zero velocity and zero biases, with gravity of -9.81 m/s² along world Z.
The optional `--image-period-ns N` checks both streams before replay.

The replay command above also saves its output to `trajectory.csv`.
Evaluate that file against itself:

```sh
cargo run --locked -p vio-cli -- evaluate trajectory.csv trajectory.csv se3 1000000000
```

The arguments are `ESTIMATE REFERENCE se3|sim3 INTERVAL_NS`:

- Both files use the CSV format that `replay` writes. The first column may be `timestamp_ns` (ns) or `timestamp_s` (seconds).
- Poses are matched by equal timestamps.
- `se3` fits rotation and translation; `sim3` also fits scale.
- `INTERVAL_NS` is the positive time between the two poses of each RPE pair, in ns. A pair needs a pose exactly `INTERVAL_NS` after its first pose in both files, with no tolerance; a matched pose without one is counted in `skipped`, and the command fails when no pair is left.

## Specification Documents

- [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md) — Functional (`REQ-001`..`REQ-012`), numerical, determinism, latency/memory (`REQ-013`..`REQ-022`), and failure-mode requirements.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Workspace crate DAG, contention-free module layout, and locked Rust public traits (`Scalar`, `So3`, `Se3`, `CameraModel`, `MotionIntegrator`, `VioError`).
- [`docs/VERIFICATION.md`](docs/VERIFICATION.md) — Analytical vs. finite-difference Jacobian gates (`< 1e-6`), FEJ 4-DoF nullspace invariants, repro-first defect workflow, and CI gates.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Eight-milestone delivery schedule (`v0.1.0`..`v1.0.0`) and measurable Definition of Done criteria.

## Workspace Crates

| Crate | Responsibility | State | External Runtime Deps |
| --- | --- | --- | --- |
| `vio-math` | Fixed-size matrices, Cholesky and QR, `SO(3)`/`SE(3)`/`Sim(3)` maps and Jacobians | Library | None (`no_std` core) |
| `vio-camera` | Pinhole, radial-tangential, Kannala-Brandt, double-sphere and omnidirectional models, stereo rectification, projection Jacobians | Library | None (`no_std` core) |
| `vio-imu` | On-manifold IMU pre-integration, bias Jacobians, noise covariance propagation | Library | None (`no_std` core) |
| `vio-frontend` | FAST detection, pyramidal KLT, seeded RANSAC, parallax-based keyframe selection | Library | None (`no_std` core) |
| `vio-backend` | Sliding-window Levenberg-Marquardt, robust losses, Schur elimination, FEJ marginalization | Library; analytic inertial Jacobians ([#672](https://github.com/gokselozgur5/vio-core/issues/672)) and window assembly ([#674](https://github.com/gokselozgur5/vio-core/issues/674)) are missing | None (`no_std` core) |
| `vio-loop` | BRIEF descriptors, binary vocabulary tree, place retrieval | Library; wider descriptor ([#700](https://github.com/gokselozgur5/vio-core/issues/700)), geometric verification ([#72](https://github.com/gokselozgur5/vio-core/issues/72)) and `Sim(3)` pose graph ([#73](https://github.com/gokselozgur5/vio-core/issues/73)) are missing | None (`no_std` core) |
| `vio-ffi` | C ABI for estimator lifecycle, initialization and input validation, with pointer and panic guards | Partial; does not run the estimator ([#253](https://github.com/gokselozgur5/vio-core/issues/253)), surface not frozen ([#90](https://github.com/gokselozgur5/vio-core/issues/90)), needs `std` ([#699](https://github.com/gokselozgur5/vio-core/issues/699)) | None |
| `vio-cli` | `vio-cli replay` for inertial replay and `vio-cli evaluate ESTIMATE REFERENCE se3\|sim3 INTERVAL_NS [--json]` for ATE/RPE evaluation; dataset loaders as library functions | Partial; report comparison and the dataset audit are not reachable from the binary ([#692](https://github.com/gokselozgur5/vio-core/issues/692)), dataset images are not decoded ([#695](https://github.com/gokselozgur5/vio-core/issues/695)) | `std` only |

A 3D trajectory viewer, `vio-viz`, is not in the workspace yet ([#79](https://github.com/gokselozgur5/vio-core/issues/79), [#80](https://github.com/gokselozgur5/vio-core/issues/80), [#81](https://github.com/gokselozgur5/vio-core/issues/81), [#82](https://github.com/gokselozgur5/vio-core/issues/82), [#83](https://github.com/gokselozgur5/vio-core/issues/83)).

All pure-Rust estimation crates (`vio-math`, `vio-camera`, `vio-imu`, `vio-frontend`, `vio-backend`, `vio-loop`) enforce `#![forbid(unsafe_code)]`; `unsafe` is confined strictly to the `vio-ffi` C-ABI boundary.

## Pipeline Architecture

The diagram is the target design. The joined estimator loop is not built yet ([#253](https://github.com/gokselozgur5/vio-core/issues/253)).

```mermaid
flowchart LR
    CAM["Camera Stream (20-60 Hz)"] --> FAST["Grid FAST + Pyramidal KLT"]
    FAST --> RANSAC["Deterministic RANSAC Gate"]
    IMU["IMU Stream (200-400 Hz)"] --> PRE["Forster SO(3) Pre-Integration"]
    RANSAC --> KF["Keyframe & Landmark Graph"]
    PRE --> FG["Sliding-Window Factor Graph"]
    KF --> FG
    FG --> SCHUR["Schur Landmark Elimination + LM Step"]
    SCHUR --> MARG["FEJ Schur Marginalization Prior"]
    MARG --> FG
    SCHUR --> POSE["6-DoF Pose, Twist & Covariance"]
```

## Mathematical Formulation

**Manifold state representation.** Each keyframe $`k`$ inside the sliding window maintains the navigation state $`x_k = (R_k, p_k, v_k, b_{g,k}, b_{a,k}) \in \mathrm{SO}(3) \times \mathbb{R}^3 \times \mathbb{R}^3 \times \mathbb{R}^3 \times \mathbb{R}^3`$, paired with inverse-depth visual landmarks $`\rho_l \in \mathbb{R}^+`$.

Tangent-space perturbations $`\delta \xi_k = (\delta \theta_k, \delta p_k, \delta v_k, \delta b_{g,k}, \delta b_{a,k}) \in \mathbb{R}^{15}`$ retract onto the rotation manifold via the right-plus operator $`R_k \leftarrow R_k \mathrm{Exp}(\delta \theta_k)`$, while Euclidean blocks update additively.

**Forster IMU pre-integration.** Raw inertial measurements between keyframes $`i`$ and $`j`$ are summarized on-manifold as $`(\Delta R_{ij}, \Delta v_{ij}, \Delta p_{ij})`$ at linearization biases $`(\bar{b}_{g,i}, \bar{b}_{a,i})`$ without re-integrating raw samples when biases shift:

```math
\Delta R_{ij}(b_{g,i}) \approx \Delta \tilde{R}_{ij} \mathrm{Exp}\!\left(\frac{\partial \Delta \bar{R}_{ij}}{\partial b_g} \delta b_{g,i}\right), \quad \Delta v_{ij}(b_i) \approx \Delta \tilde{v}_{ij} + \frac{\partial \Delta \bar{v}_{ij}}{\partial b_g}\delta b_{g,i} + \frac{\partial \Delta \bar{v}_{ij}}{\partial b_a}\delta b_{a,i}, \quad \Delta p_{ij}(b_i) \approx \Delta \tilde{p}_{ij} + \frac{\partial \Delta \bar{p}_{ij}}{\partial b_g}\delta b_{g,i} + \frac{\partial \Delta \bar{p}_{ij}}{\partial b_a}\delta b_{a,i}
```

The 15-DoF inertial residual $`r_{\mathcal{I}_{ij}} = [r_{\Delta R}^\top, r_{\Delta v}^\top, r_{\Delta p}^\top, r_{b_g}^\top, r_{b_a}^\top]^\top`$ enforces $`r_{\Delta R} = \mathrm{Log}\!\left(\Delta R_{ij}(b_{g,i})^\top R_i^\top R_j\right)`$ weighted by the propagated pre-integration covariance $`\Sigma_{ij}^{-1}`$.

**Visual reprojection residual.** A landmark anchored in host keyframe $`h`$ with inverse depth $`\rho_l`$ transforms into target camera frame $`c`$ as $`X_c = R_{bc}^\top \!\left(R_c^\top \!\left(R_h (R_{bc} \, \rho_l^{-1} \pi^{-1}(u_h) + p_{bc}) + p_h - p_c\right) - p_{bc}\right)`$, yielding the pixel/tangent residual $`r_{c,l} = z_{c,l} - \pi(X_c)`$.

**Schur-complement marginalization.** Partitioning the Levenberg-Marquardt normal equations over marginalized states $`\delta x_m`$ and retained states $`\delta x_r`$ produces the linearized prior $`H_p \, \delta x_r = b_p`$:

```math
H_p = H_{rr} - H_{rm} H_{mm}^{\dagger} H_{mr}, \qquad b_p = b_r - H_{rm} H_{mm}^{\dagger} b_m
```

First-Estimates Jacobians (FEJ) freeze linearization points on marginalized variables so 4-DoF global yaw and translation unobservability is preserved without spurious information gain.

## Design Invariants & Verification Targets

These are the targets that the design is held to.

| Invariant | Specification Target | Verification Gate |
| --- | --- | --- |
| Analytical Jacobian accuracy | Central finite-difference discrepancy $`\Vert J_{\text{analytic}} - J_{\text{fd}}\Vert _\infty < 10^{-6}`$ including small-angle Taylor regimes | Manifold, IMU, and camera Jacobian test suites |
| Covariance & Hessian conditioning | Explicit $`P \leftarrow \frac{1}{2}(P + P^\top)`$ symmetrization, damped Cholesky solve, and PSD eigenvalue clamping (marginalized priors: $`\lambda \ge 0`$; pre-integration covariance, clamped once per integration call: $`\lambda \ge -16\,\varepsilon \max_{ij} \lvert P_{ij} \rvert`$) | Positive semi-definite conditioning assertions |
| Deterministic execution | Zero ambient OS RNG; fixed-seed `XorShift64` RANSAC sampling and canonical landmark/keyframe iteration order | Bitwise-identical trajectory checksum across runs |
| Memory & type safety | `#![forbid(unsafe_code)]` across pure-Rust crates; pre-allocated sliding-window arenas during steady-state optimization | `cargo clippy -- -D warnings` and C-ABI boundary tests |
| Zero external solver coupling | Self-contained Rust linear algebra and manifold primitives with zero C++, BLAS, LAPACK, or runtime crate dependencies | Dependency tree audit (`cargo tree --edges normal`) |

## Milestone Roadmap

This is the delivery schedule, not the current state.
Open work includes stereo factors ([#63](https://github.com/gokselozgur5/vio-core/issues/63)), extrinsic and clock-offset calibration ([#64](https://github.com/gokselozgur5/vio-core/issues/64), [#65](https://github.com/gokselozgur5/vio-core/issues/65)), pose-graph loop closure ([#73](https://github.com/gokselozgur5/vio-core/issues/73)), batch dataset metrics ([#78](https://github.com/gokselozgur5/vio-core/issues/78)) and the frozen C ABI ([#90](https://github.com/gokselozgur5/vio-core/issues/90)).

| Milestone | Scope | Exit Gate |
| --- | --- | --- |
| `v0.1.0` Manifold & Camera Foundations | `vio-math` (`SO(3)`/`SE(3)` Lie groups, Cholesky/QR) and `vio-camera` (pinhole, equidistant, distortion Jacobians) | `< 1e-6` finite-difference Jacobian verification across singularity boundaries |
| `v0.2.0` Visual Front-End & IMU Pre-Integration | `vio-imu` (Forster manifold pre-integration, covariance/bias propagation) and `vio-frontend` (FAST, pyramidal KLT, seeded RANSAC) | Bias-relinearization accuracy and outlier-contaminated synthetic tracking tests |
| `v0.3.0` Sliding-Window Factor-Graph Solver | `vio-backend` (Levenberg-Marquardt solver, Huber/Cauchy loss, Schur landmark elimination, FEJ marginalization prior) | 4-DoF unobservable nullspace preservation and closed-trajectory convergence |
| `v0.4.0` Trajectory Benchmarks & C-ABI | `vio-ffi` (`repr(C)` zero-copy C-ABI) and `vio-cli` (deterministic inertial-visual replay, ATE/RPE drift benchmarks) | Reproducible GNSS-denied drift bounds and C header/ABI layout assertions |
| `v0.5.0` Stereo, Fisheye & Online Extrinsic Calibration | Stereo epipolar factors, double-sphere/omnidirectional models, and online camera-IMU spatial/temporal calibration | Direct metric scale recovery and `< 1e-6` extrinsic/temporal Jacobian verification |
| `v0.6.0` Binary Vocabulary & Sim(3) Pose-Graph Loop Closure | `vio-loop` (BRIEF/ORB descriptors, binary vocabulary tree, geometric verification, 7-DoF `Sim(3)` pose graph) | Zero false-positive loop merges and long-horizon drift collapse under deterministic replay |
| `v0.7.0` Dataset Suite & WebGPU 3D Trajectory Studio | Native EuRoC/TUM-VI dataset loaders, batch ATE/RPE suite, and `vio-viz` WASM/WebGPU 3D trajectory visualizer | Deterministic benchmark regression reports and interactive 60 FPS 3D frustum/cloud playback |
| `v1.0.0` Production Hardening, SIMD Kernels & Certification | Zero-allocation steady-state arenas, SIMD image-patch kernels, malformed-input fuzzing, and frozen `1.0` C-ABI | Zero steady-state heap allocations, `< 5 ms` / `< 10 ms` latency budgets, and ABI certification |

## License

MIT. See [`LICENSE`](LICENSE).

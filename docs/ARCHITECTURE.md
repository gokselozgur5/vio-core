# System Architecture & Crate Contracts

`vio-core` is organized as a layered Rust Cargo workspace with strict acyclic crate dependencies, isolated single-purpose source modules, and frozen foundation traits.

## 1. Workspace Crate Dependency DAG

```mermaid
flowchart TD
    MATH["vio-math (no_std Lie Groups & Dense Solvers)"]
    CAM["vio-camera (no_std Projection & Distortion Models)"]
    IMU["vio-imu (no_std Forster Pre-Integration)"]
    FE["vio-frontend (FAST, Pyramidal KLT & Seeded RANSAC)"]
    BE["vio-backend (Sliding-Window LM & FEJ Marginalization)"]
    LOOP["vio-loop (Binary Vocabulary & Sim(3) Pose Graph)"]
    FFI["vio-ffi (repr(C) Zero-Copy C-ABI)"]
    CLI["vio-cli (EuRoC/TUM-VI Runner & ATE/RPE Suite)"]
    VIZ["vio-viz (WASM/WebGPU 3D Trajectory Studio)"]

    MATH --> CAM
    MATH --> IMU
    CAM --> FE
    CAM --> BE
    IMU --> BE
    FE --> BE
    BE --> LOOP
    BE --> FFI
    LOOP --> FFI
    BE --> CLI
    LOOP --> CLI
    CLI --> VIZ
```

## 2. Contention-Free Directory & Module Ownership Rules

| Workspace Path | Submodule Layout | Isolation & Safety Rule |
| --- | --- | --- |
| `crates/vio-math/src/` | `scalar.rs`, `matrix.rs`, `linalg.rs`, `so3.rs`, `se3.rs`, `sim3.rs`, `error.rs` | `#![no_std]` + `#![forbid(unsafe_code)]`; zero external runtime dependencies. |
| `crates/vio-camera/src/` | `traits.rs`, `pinhole.rs`, `equidistant.rs`, `double_sphere.rs`, `stereo.rs` | `#![no_std]` + `#![forbid(unsafe_code)]`; depends only on `vio-math`. |
| `crates/vio-imu/src/` | `sample.rs`, `bias.rs`, `preintegration.rs`, `covariance.rs` | `#![no_std]` + `#![forbid(unsafe_code)]`; depends only on `vio-math`. |
| `crates/vio-frontend/src/` | `image.rs`, `pyramid.rs`, `fast.rs`, `klt.rs`, `ransac.rs`, `tracker.rs` | `#![forbid(unsafe_code)]`; deterministic `XorShift64` seed injected explicitly. |
| `crates/vio-backend/src/` | `state.rs`, `factors/`, `robust.rs`, `schur.rs`, `marginalization.rs`, `solver.rs` | `#![forbid(unsafe_code)]`; each factor resides in its own file under `factors/`. |
| `crates/vio-loop/src/` | `descriptor.rs`, `vocab_tree.rs`, `place_recognition.rs`, `pose_graph.rs` | `#![forbid(unsafe_code)]`; optional `v0.6.0` loop-closure extension crate. |
| `crates/vio-ffi/src/` | `types.rs`, `handle.rs`, `abi.rs` | Sole crate permitted to use `unsafe` (`#![deny(unsafe_op_in_unsafe_fn)]`). |
| `crates/vio-cli/src/` & `crates/vio-viz/src/` | `euroc.rs`, `tum_vi.rs`, `metrics.rs`, `main.rs` / `scene.rs`, `frustum.rs` | Offline dataset evaluation (`std`) and `v0.7.0` WebGPU visualization surfaces. |

- **Thin `lib.rs` rule:** Every crate's `lib.rs` contains only crate-level lint attributes, `mod` declarations, and `pub use` re-exports so parallel feature branches never contend over implementation code in root files.
- **Right-perturbation convention:** All manifold Jacobians use right-tangent updates ($R \oplus \delta\theta = R \operatorname{Exp}(\delta\theta)$ and $T \oplus \delta\xi = T \operatorname{Exp}(\delta\xi)$ with $\delta\xi = [\delta\rho^\top, \delta\theta^\top]^\top \in \mathbb{R}^6$).

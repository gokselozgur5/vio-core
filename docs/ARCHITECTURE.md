# System Architecture & Crate Contracts

`vio-core` is organized as a layered Rust Cargo workspace with strict acyclic crate dependencies, isolated single-purpose source modules, and frozen foundation traits.

## 1. Workspace Crate Dependency DAG

```mermaid
flowchart TD
    MATH["vio-math (no_std Lie Groups & Dense Solvers)"]
    CAM["vio-camera (no_std Projection & Distortion Models)"]
    IMU["vio-imu (no_std Forster Pre-Integration)"]
    FE["vio-frontend (no_std FAST, Pyramidal KLT & Seeded RANSAC)"]
    BE["vio-backend (no_std Sliding-Window LM & FEJ Marginalization)"]
    LOOP["vio-loop (no_std Binary Vocabulary & Sim(3) Pose Graph)"]
    FFI["vio-ffi (repr(C) Zero-Copy C-ABI)"]
    CLI["vio-cli (EuRoC/TUM-VI Runner & ATE/RPE Suite)"]
    VIZ["vio-viz (WASM/WebGPU 3D Trajectory Studio)"]

    MATH --> CAM
    MATH --> IMU
    MATH --> FE
    CAM -.-> FE
    CAM --> BE
    IMU --> BE
    IMU --> CLI
    FE -.-> BE
    FE --> LOOP
    FE --> CLI
    BE -.-> LOOP
    BE --> FFI
    LOOP -.-> FFI
    BE -.-> CLI
    LOOP -.-> CLI
    CLI -.-> VIZ
```

Solid arrows are dependencies in the manifests today and dashed arrows are planned (including `vio-frontend` to `vio-backend` in #253 and the `vio-viz` crate in #79), an arrow points from a crate to the crate that uses it, and direct `vio-math` dependencies implied by another edge are not drawn.

## 2. Contention-Free Directory & Module Ownership Rules

| Workspace Path | Submodule Layout | Isolation & Safety Rule |
| --- | --- | --- |
| `crates/vio-math/src/` | `scalar.rs`, `matrix.rs`, `linalg.rs`, `so3.rs`, `se3.rs`, `sim3.rs`, `error.rs` | `#![no_std]` + `#![forbid(unsafe_code)]`; zero external runtime dependencies. |
| `crates/vio-camera/src/` | `traits.rs`, `pinhole.rs`, `kb.rs`, `double_sphere.rs`, `rectify.rs` | `#![no_std]` + `#![forbid(unsafe_code)]`; depends only on `vio-math`. |
| `crates/vio-imu/src/` | `interval.rs`, `motion.rs`, `boundary.rs`, `gap.rs`, `cov.rs` | `#![no_std]` + `#![forbid(unsafe_code)]`; depends only on `vio-math`. |
| `crates/vio-frontend/src/` | `pyramid.rs`, `fast.rs`, `klt.rs`, `ransac.rs`, `track.rs`, `track_table.rs` | `#![no_std]` + `#![forbid(unsafe_code)]`; deterministic `XorShift64` seed injected explicitly. |
| `crates/vio-backend/src/` | `state.rs`, `inertial.rs`, `visual.rs`, `robust.rs`, `schur.rs`, `marginalize.rs`, `lm.rs` | `#![no_std]` + `#![forbid(unsafe_code)]`; factors are flat files in `src/`, such as `inertial.rs` and `visual.rs`, and marginalization is in `marginalize.rs`. |
| `crates/vio-loop/src/` | `descriptor.rs`, `retrieve.rs`, `temporal.rs`, `vocab.rs`; planned (#73): `pose_graph.rs` | `#![no_std]` + `#![forbid(unsafe_code)]`; optional `v0.6.0` loop-closure extension crate. |
| `crates/vio-ffi/src/` | `types.rs`, `handle.rs`, `abi.rs` | Sole crate permitted to use `unsafe` (`#![deny(unsafe_op_in_unsafe_fn)]`). |
| `crates/vio-cli/src/` & `crates/vio-viz/src/` | `euroc.rs`, `tum_vi.rs`, `metrics.rs`, `main.rs` / planned (#79-#83): `scene.rs`, `frustum.rs` | Offline dataset evaluation (`std`) and `v0.7.0` WebGPU visualization surfaces (`vio-viz` is planned, #79-#83). |

- **Thin `lib.rs` rule:** Every crate's `lib.rs` contains only crate-level lint attributes, `mod` declarations, and `pub use` re-exports so parallel feature branches never contend over implementation code in root files.
- **Right-perturbation convention:** All manifold Jacobians use right-tangent updates ($`R \oplus \delta\theta = R \mathrm{Exp}(\delta\theta)`$ and $`T \oplus \delta\xi = T \mathrm{Exp}(\delta\xi)`$ with $`\delta\xi = [\delta\rho^\top, \delta\theta^\top]^\top \in \mathbb{R}^6`$).

## 3. Locked Core Rust Public Contracts

All foundational crates bind to the frozen public types and trait signatures below (`Matrix<T, const R: usize, const C: usize>` and `Vec3<T> = Matrix<T, 3, 1>` reside in `vio-math`):

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VioError {
    NonFiniteInput,
    SingularMatrix,
    InvalidParameter,
    InvalidProjection,
    InvalidImuSample,
    NonMonotonicTimestamp,
    ConvergenceFailure,
}

pub trait Scalar: Copy + PartialOrd + core::fmt::Debug + 'static
    + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self> {
    const ZERO: Self; const ONE: Self; const EPSILON: Self;
    fn sqrt(self) -> Self; fn sin_cos(self) -> (Self, Self); fn atan2(self, x: Self) -> Self;
    fn abs(self) -> Self; fn is_finite(self) -> bool;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct So3<T: Scalar> { mat: Matrix<T, 3, 3> } // exp, log, right_jacobian, compose, inverse, act, normalize

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Se3<T: Scalar> { pub rot: So3<T>, pub trans: Vec3<T> } // exp, log, adjoint, compose, inverse, act

pub trait CameraModel<T: Scalar>: Copy + Send + Sync {
    fn project(&self, p_cam: &Vec3<T>) -> Result<[T; 2], VioError>;
    fn project_with_jacobian(&self, p_cam: &Vec3<T>) -> Result<([T; 2], Matrix<T, 2, 3>), VioError>;
    fn unproject(&self, pixel: &[T; 2]) -> Result<Vec3<T>, VioError>;
    fn unproject_batch(&self, pixels: &[[T; 2]], rays: &mut [Result<Vec3<T>, VioError>]) -> Result<(), VioError> { /* default: calls unproject per pixel */ }
}

// `vio-imu`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionDelta<T: Scalar = EstimatorScalar> {
    pub rotation: So3<T>,
    pub velocity: Vec3<T>,
    pub position: Vec3<T>,
}

impl<T: Scalar + From<u8>> MotionIntegrator<T> {
    pub fn delta(&self) -> MotionDelta<T>;
    pub fn biases(&self) -> (Vec3<T>, Vec3<T>);
    pub fn covariance(&self) -> MotionCovariance<T>;
    pub fn rotation_gyro_bias_jacobian(&self) -> Matrix<T, 3, 3>;
    pub fn velocity_gyro_bias_jacobian(&self) -> Matrix<T, 3, 3>;
    pub fn velocity_accel_bias_jacobian(&self) -> Matrix<T, 3, 3>;
    pub fn position_gyro_bias_jacobian(&self) -> Matrix<T, 3, 3>;
    pub fn position_accel_bias_jacobian(&self) -> Matrix<T, 3, 3>;
}
```

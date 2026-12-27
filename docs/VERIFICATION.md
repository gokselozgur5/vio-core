# Verification Matrix & Engineering Quality Gates

Every mathematical primitive, sensor residual, and optimization step in `vio-core` must pass quantitative numerical verification before integration.

## 1. Mathematical & Numerical Verification Matrix

Right-tangent analytical Jacobians $`J_{\text{analytic}}`$ are validated against central finite differences evaluated on the target manifold with step size $`h = 10^{-7}`$:

```math
[J_{\text{fd}}]_{:,i} = \frac{f(x \oplus h e_i) \ominus f(x \oplus (-h e_i))}{2h}, \qquad \|J_{\text{analytic}} - J_{\text{fd}}\|_\infty < 10^{-6}
```

| Invariant Domain | Crate Scope | Quantitative Pass Criterion | Edge Regimes Covered |
| --- | --- | --- | --- |
| Lie group `Exp`/`Log` & Jacobians | `vio-math` | $`\Vert J_r - J_{r,\text{fd}}\Vert _\infty < 10^{-6}`$ and $`\Vert \mathrm{Log}(\mathrm{Exp}(\xi)) - \xi\Vert _\infty < 10^{-12}`$ | $`\theta = 0`$, $`\theta \in [10^{-10}, 10^{-6}]`$, and $`\theta \to \pi - 10^{-5}`$ |
| `SO(3)` manifold orthonormality | `vio-math`, `vio-imu` | $`\Vert R^\top R - I\Vert _F < 10^{-12}`$ and $`\Vert \det(R) - 1\Vert  < 10^{-12}`$ after $`10^5`$ chained updates | High-rate angular velocity integration and polar re-projection |
| Camera projection & unprojection | `vio-camera` | $`\Vert \pi(\pi^{-1}(u)) - u\Vert _\infty < 10^{-10}`$ px and $`\Vert \partial \pi / \partial X - J_{\text{fd}}\Vert _\infty < 10^{-6}`$ | Optical axis ($`Z \to 0^+`$), wide-FOV fisheye ($`\theta > 110^\circ`$), stereo baseline |
| Forster IMU bias relinearization | `vio-imu` | First-order bias-corrected $`(\Delta R, \Delta v, \Delta p)`$ matches full re-integration within $`< 10^{-4}`$ over $`\Vert \delta b\Vert  \le 0.02`$ | Zero acceleration, high-jerk segments, and variable $`\Delta t`$ intervals |
| Reprojection & inertial factors | `vio-backend` | All pose, velocity, bias, extrinsic, and inverse-depth Jacobians satisfy $`\Vert J - J_{\text{fd}}\Vert _\infty < 10^{-6}`$ | Near-horizon landmarks ($`\rho \to 10^{-4}`$) and Huber/Cauchy transition thresholds |
| FEJ 4-DoF unobservable nullspace | `vio-backend` | Sliding-window + marginalized prior Hessian retains 4-DoF global yaw/position nullspace ($`\lambda_{1..4} / \lambda_5 < 10^{-9}`$) | Sequential keyframe marginalization across closed-loop synthetic trajectories |
| PSD covariance & Schur prior | `vio-imu`, `vio-backend` | $`\Vert H_p - H_p^\top\Vert _\infty = 0`$ and $`\lambda_{\min}(H_p) \ge 0`$ after eigenvalue clamping; Cholesky residual $`< 10^{-10}`$ | Rank-deficient landmark blocks and ill-conditioned pseudo-inverse elimination |

## 2. Repro-First Defect Resolution Protocol

Every numerical, algorithmic, or memory-boundary defect follows a strict two-commit resolution sequence:

1. **Isolated reproduction commit:** Introduce a minimal, deterministic unit or integration test with fixed synthetic inputs that reproduces the defect and fails cleanly against the unpatched logic (or asserts the broken invariant under an explicit regression harness).
2. **Surgical fix commit:** Apply the minimal mathematical or structural correction in a separate atomic commit that turns the reproduction test green without altering unrelated tolerances or public contracts.

## 3. Deterministic Seed & Ordering Policy

- **Canonical PRNG:** All randomized algorithms (2-point/5-point RANSAC, synthetic noise injection) accept an explicit 64-bit `XorShift64` state seeded by default with `0x5649_4F5F_434F_5245`. `Vocabulary::train` in `crates/vio-loop/src/vocab.rs` takes no seed and starts each node from its first distinct words in input order, up to the branching factor, so for the same words and tree parameters the result depends only on input order.
- **Zero ambient non-determinism:** Reading OS entropy, wall-clock timestamps inside estimator math, or `std::collections::HashMap` iteration order is prohibited; factor assembly iterates strictly in ascending `(KeyframeId, LandmarkId)` order.
- **Bitwise replay parity:** Re-running the same dataset sequence on the same target architecture must emit bitwise-identical pose states (`f64::to_bits`) and identical trajectory checksums.

## 4. Continuous Integration Quality Gates

| Gate | Command / Check | Blocking Requirement |
| --- | --- | --- |
| Formatting | `cargo fmt --all -- --check` | Zero formatting diffs across all workspace crates |
| Static lints | `cargo clippy --workspace --all-targets -- -D warnings` and `cargo clippy -p vio-ffi --all-targets --features panic-injection -- -D warnings` | Zero warnings; `#![forbid(unsafe_code)]` enforced outside `vio-ffi` |
| Documentation | `RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps` | Zero rustdoc warnings, including broken intra-doc links |
| Dependency audit | `cargo tree --locked --workspace --edges normal --prefix none --target all --all-features` | Every non-empty line names a `vio-` workspace crate: zero external runtime crates, zero C++/BLAS/LAPACK links |
| Unit & Jacobian suite | `cargo test --workspace` | 100% pass across analytical vs. finite-difference Jacobian, nullspace, and PSD suites |
| `no_std` compilation | `cargo check --locked --no-default-features --target thumbv7em-none-eabihf -p vio-math -p vio-camera -p vio-imu -p vio-frontend -p vio-backend -p vio-loop` | `vio-math`, `vio-camera`, `vio-imu`, `vio-frontend`, `vio-backend`, `vio-loop` compile for the bare-metal target without `std` |
| C-ABI & memory safety | `cargo test -p vio-ffi` and `cargo test -p vio-ffi --features panic-injection --test isolation` | Validated struct sizes/alignments, null-pointer guards, and panic containment |
| Closing keywords | `bash .github/scripts/closing-keywords.sh` on the pull request description and on the commit messages of the pull request | A closing keyword before an issue number stands only on a line of its own, with an optional colon and final period |

## 5. Cost of the Composition Correction

`So3::compose` against a plain 3x3 product on the same chain of rotations, release profile, one run on a shared Apple M2 (`rustc 1.100.0`).
The ratio is the main figure; the times move with machine load.
`compose` minus the plain product is the cost of the correction together with the finiteness check.

| Scalar | `compose` (ns per call) | Plain product (ns per call) | Ratio |
| --- | --- | --- | --- |
| `f32` | 33.86 | 4.69 | 7.23 |
| `f64` | 26.05 | 4.03 | 6.47 |

Command: `cargo test --release -p vio-math --test compose_cost -- --ignored --nocapture`

## 6. Per-Commit Checks and Bisecting `main`

A rebase merge puts every commit of a pull request on `main`, so CI runs `cargo test --locked --workspace` on each of them.
A deliberate reproduction commit declares itself with the trailer `Expected-Failure: <reason>` in its message; it must build and its tests must fail.

The same job reads the messages of these commits with `.github/scripts/closing-keywords.sh`, because GitHub applies a closing keyword of a commit message when the commit reaches `main`.

One known broken range predates this check: `a3297e6` to `9e12277` (#254, merged through #286).
It starts with the reproduction test `a3297e6`, continues with the implementation commits `36a3841` to `574e00d`, and ends when `95ae25f` updates the last affected test.
`cargo test --locked --workspace` fails on every commit in it.
When `git bisect` lands inside it, use `git bisect skip`, or skip the range up front:

```sh
git bisect skip a3297e6^..95ae25f^
```

## 7. Covariance of a Span Split Between Two Samples

`ImageSpan::split_at` interpolates the boundary as `b = (1 - w) s1 + w s2`.
The integrator treats `b` as an independent sample with the full per-sample noise, but its variance is `(1 - w)^2 + w^2` of that and it is correlated with `s1` or `s2`.
This correlation is not modelled.

`crates/vio-imu/tests/split_cov.rs` adds noise to three original samples 10 ms apart, splits each replay, and divides the sample variance by the propagated variance (40000 replays, fixed seed, `f64`, `aarch64-apple-darwin`).
A ratio above 1 means the reported variance is too small.

| Split | Part | Rotation | Velocity | Position | Asserted |
| --- | --- | --- | --- | --- | --- |
| 15 ms (`w = 0.5`) | before | 1.172 to 1.186 | 1.174 to 1.184 | 1.055 to 1.065 | 1.179, 1.179, 1.058, each +/- 0.03 |
| 15 ms (`w = 0.5`) | after | 1.241 to 1.262 | 1.234 to 1.247 | 1.234 to 1.247 | 1.25 +/- 0.03 |
| 10 ms (on a sample) | both | 0.992 to 1.009 | 0.992 to 1.008 | 0.992 to 1.008 | 1 +/- 0.03 |

Bound: to first order in the noise, and with independent samples, the true covariance of either part is at most twice the propagated one in every direction, so a standard deviation is understated by at most a factor of 1.41.
For a part that is a single interval with decoupled axes, the variance ratio is `1 + (1 - w)^2` before the image and `1 + w^2` after it.
The bound is derived, not measured; only `w = 0.5` was replayed.

The two parts also share the noise of `s1` and `s2`.
The covariance between the parts is neither modelled nor covered by this bound, so combining them as independent can be further off.

## 8. Cost of the Software Elementary Functions

`vio-math` computes `sqrt`, `sin_cos` and `atan2` in software, so every call through it pays this cost.
`So3::exp`, which the IMU integration calls on every interval, uses `sqrt` and, above its small-angle threshold, `sin_cos`.
`So3::compose`, which section 5 measures for #302, calls none of the three, so its cost there is separate.
The `f64` functions against `std`, release profile, one run on a shared Apple M2 (`rustc 1.100.0`), independent calls with the results summed, best of 7 rounds of 1,000,000 calls.
`sqrt` includes the final rounding correction.
The ratio is the main figure; the times move with machine load, and calls chained on each other's results cost differently.

| Function | `vio-math` (ns per call) | `std` (ns per call) | Ratio |
| --- | --- | --- | --- |
| `sqrt` | 13.39 | 0.96 | 14.00 |
| `sin_cos` | 53.79 | 4.52 | 11.90 |
| `atan2` | 18.27 | 7.68 | 2.38 |

Command: `cargo test --release -p vio-math --test elementary_cost -- --ignored --nocapture`

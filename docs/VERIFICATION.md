# Verification Matrix & Engineering Quality Gates

Every mathematical primitive, sensor residual, and optimization step in `vio-core` must pass quantitative numerical verification before integration.

## 1. Mathematical & Numerical Verification Matrix

Right-tangent analytical Jacobians $J_{\text{analytic}}$ are validated against central finite differences evaluated on the target manifold with step size $h = 10^{-7}$:

$$[J_{\text{fd}}]_{:,i} = \frac{f(x \oplus h e_i) \ominus f(x \oplus (-h e_i))}{2h}, \qquad \|J_{\text{analytic}} - J_{\text{fd}}\|_\infty < 10^{-6}$$

| Invariant Domain | Crate Scope | Quantitative Pass Criterion | Edge Regimes Covered |
| --- | --- | --- | --- |
| Lie group `Exp`/`Log` & Jacobians | `vio-math` | $\|J_r - J_{r,\text{fd}}\|_\infty < 10^{-6}$ and $\|\operatorname{Log}(\operatorname{Exp}(\xi)) - \xi\|_\infty < 10^{-12}$ | $\theta = 0$, $\theta \in [10^{-10}, 10^{-6}]$, and $\theta \to \pi - 10^{-5}$ |
| `SO(3)` manifold orthonormality | `vio-math`, `vio-imu` | $\|R^\top R - I\|_F < 10^{-12}$ and $\|\det(R) - 1\| < 10^{-12}$ after $10^5$ chained updates | High-rate angular velocity integration and polar re-projection |
| Camera projection & unprojection | `vio-camera` | $\|\pi(\pi^{-1}(u)) - u\|_\infty < 10^{-10}$ px and $\|\partial \pi / \partial X - J_{\text{fd}}\|_\infty < 10^{-6}$ | Optical axis ($Z \to 0^+$), wide-FOV fisheye ($\theta > 110^\circ$), stereo baseline |
| Forster IMU bias relinearization | `vio-imu` | First-order bias-corrected $(\Delta R, \Delta v, \Delta p)$ matches full re-integration within $< 10^{-4}$ over $\|\delta b\| \le 0.02$ | Zero acceleration, high-jerk segments, and variable $\Delta t$ intervals |
| Reprojection & inertial factors | `vio-backend` | All pose, velocity, bias, extrinsic, and inverse-depth Jacobians satisfy $\|J - J_{\text{fd}}\|_\infty < 10^{-6}$ | Near-horizon landmarks ($\rho \to 10^{-4}$) and Huber/Cauchy transition thresholds |
| FEJ 4-DoF unobservable nullspace | `vio-backend` | Sliding-window + marginalized prior Hessian retains 4-DoF global yaw/position nullspace ($\lambda_{1..4} / \lambda_5 < 10^{-9}$) | Sequential keyframe marginalization across closed-loop synthetic trajectories |
| PSD covariance & Schur prior | `vio-imu`, `vio-backend` | $\|H_p - H_p^\top\|_\infty = 0$ and $\lambda_{\min}(H_p) \ge 0$ after eigenvalue clamping; Cholesky residual $< 10^{-10}$ | Rank-deficient landmark blocks and ill-conditioned pseudo-inverse elimination |

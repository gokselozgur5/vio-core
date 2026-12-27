use vio_math::{So3, Vec3};

fn quaternion([x, y, z]: [f64; 3]) -> [f64; 4] {
    let half = x.hypot(y).hypot(z) * 0.5;
    let (sin, cos) = half.sin_cos();
    let scale = if half == 0.0 { 0.5 } else { 0.5 * sin / half };
    [cos, scale * x, scale * y, scale * z]
}

fn assert_centered_difference(angle: f64) {
    let phi = [2.0, -3.0, 6.0].map(|component| angle * component / 7.0);
    let rotation = Vec3::from_rows(phi.map(|component| [component]));
    let [w, x, y, z] = quaternion(phi);
    let mut expected = [[[0.0; 3]; 3]; 2];
    const H: f64 = 1e-7;
    for column in 0..3 {
        let mut plus = phi;
        let mut minus = phi;
        plus[column] += H;
        minus[column] -= H;
        let plus = quaternion(plus);
        let minus = quaternion(minus);
        let [dw, dx, dy, dz] = std::array::from_fn(|i| (plus[i] - minus[i]) / (2.0 * H));
        // Vector parts of q' * conj(q) and conj(q) * q'.
        let common = [w * dx - x * dw, w * dy - y * dw, w * dz - z * dw];
        let cross = [y * dz - z * dy, z * dx - x * dz, x * dy - y * dx];
        for row in 0..3 {
            expected[0][row][column] = 2.0 * (common[row] + cross[row]);
            expected[1][row][column] = 2.0 * (common[row] - cross[row]);
        }
    }

    let left = So3::left_jacobian(&rotation).unwrap();
    let right = So3::right_jacobian(&rotation).unwrap();
    for (actual, expected) in [left, right].into_iter().zip(expected) {
        for (row, expected) in actual.into_rows().into_iter().zip(expected) {
            let error: f64 = row
                .into_iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .sum();
            assert!(error < 1e-6, "angle {angle:e}, row error {error:e}");
        }
    }
}

#[test]
fn both_tangents_match_centered_differences_on_a_tilted_axis() {
    assert_centered_difference(0.9);
}

#[test]
fn centered_differences_cover_small_angles_and_near_pi() {
    for angle in [0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 0.031, 0.032] {
        assert_centered_difference(angle);
    }
    for offset in [-1e-5, -1e-7, 0.0, 1e-7, 1e-5] {
        assert_centered_difference(core::f64::consts::PI + offset);
    }
}

macro_rules! inverse_products {
    ($name:ident, $scalar:ty, $pi:expr, $tolerance:expr) => {
        #[test]
        fn $name() {
            for angle in [0.0, 1e-10, 1e-7, 0.031, 0.032, 0.9, $pi - 1e-5] {
                let phi = Vec3::<$scalar>::from_rows(
                    [2.0, -3.0, 6.0].map(|component| [angle * component / 7.0]),
                );
                let pairs = [
                    (So3::left_jacobian(&phi), So3::left_jacobian_inverse(&phi)),
                    (So3::right_jacobian(&phi), So3::right_jacobian_inverse(&phi)),
                ];
                for (jacobian, inverse) in pairs {
                    let (jacobian, inverse) = (jacobian.unwrap(), inverse.unwrap());
                    for product in [
                        jacobian.checked_mul(&inverse),
                        inverse.checked_mul(&jacobian),
                    ] {
                        for (i, row) in product.unwrap().into_rows().into_iter().enumerate() {
                            for (j, value) in row.into_iter().enumerate() {
                                let expected = if i == j { 1.0 } else { 0.0 };
                                if angle == 0.0 {
                                    assert_eq!(value, expected);
                                } else {
                                    assert!((value - expected).abs() < $tolerance);
                                }
                            }
                        }
                    }
                }
            }
        }
    };
}

inverse_products!(inverse_products_f32, f32, core::f32::consts::PI, 1e-6);
inverse_products!(inverse_products_f64, f64, core::f64::consts::PI, 1e-10);

macro_rules! checked_inputs {
    ($name:ident, $scalar:ty, $tau:expr) => {
        #[test]
        fn $name() {
            use vio_math::VioError;

            for phi in [
                [<$scalar>::NAN, 0.0, 0.0],
                [0.0, <$scalar>::INFINITY, 0.0],
                [<$scalar>::MAX; 3],
            ] {
                let rotation = Vec3::from_rows(phi.map(|component| [component]));
                for result in [
                    So3::left_jacobian(&rotation),
                    So3::right_jacobian(&rotation),
                    So3::left_jacobian_inverse(&rotation),
                    So3::right_jacobian_inverse(&rotation),
                ] {
                    assert_eq!(result, Err(VioError::NonFiniteInput));
                }
            }

            let full_turn = Vec3::from_rows([[$tau], [0.0], [0.0]]);
            assert!(So3::left_jacobian(&full_turn).is_ok());
            assert!(So3::right_jacobian(&full_turn).is_ok());
            assert_eq!(
                So3::left_jacobian_inverse(&full_turn),
                Err(VioError::SingularMatrix)
            );
            assert_eq!(
                So3::right_jacobian_inverse(&full_turn),
                Err(VioError::SingularMatrix)
            );
            let nearby = Vec3::from_rows([[$tau - 1e-3], [0.0], [0.0]]);
            assert!(So3::left_jacobian_inverse(&nearby).is_ok());
            assert!(So3::right_jacobian_inverse(&nearby).is_ok());
        }
    };
}

checked_inputs!(checked_inputs_f32, f32, core::f32::consts::TAU);
checked_inputs!(checked_inputs_f64, f64, core::f64::consts::TAU);

type Entries = [[f64; 3]; 3];

/// Left Jacobian from a long series below 0.3 rad and the closed form above.
fn reference(phi: [f64; 3]) -> Entries {
    let [x, y, z] = phi;
    let t = x.hypot(y).hypot(z);
    let (a, b) = if t < 0.3 {
        let (mut a, mut b, mut term) = (0.0, 0.0, 0.5);
        for k in 0..8 {
            let n = f64::from(2 * k);
            a += term;
            b += term / (n + 3.0);
            term *= -t * t / ((n + 3.0) * (n + 4.0));
        }
        (a, b)
    } else {
        let sin_half = (0.5 * t).sin();
        (
            2.0 * sin_half * sin_half / (t * t),
            (t - t.sin()) / (t * t * t),
        )
    };
    let skew = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let square: f64 = (0..3).map(|k| skew[i][k] * skew[k][j]).sum();
            f64::from(u8::from(i == j)) + a * skew[i][j] + b * square
        })
    })
}

fn inverse(m: Entries) -> Entries {
    let cofactor = |i: usize, j: usize| {
        let [r, s] = [(i + 1) % 3, (i + 2) % 3];
        let [c, d] = [(j + 1) % 3, (j + 2) % 3];
        m[r][c] * m[s][d] - m[r][d] * m[s][c]
    };
    let det: f64 = (0..3).map(|j| m[0][j] * cofactor(0, j)).sum();
    std::array::from_fn(|i| std::array::from_fn(|j| cofactor(j, i) / det))
}

#[test]
fn jacobians_stay_within_rounding_of_a_long_series() {
    let sweep = (0..=2000).map(|i| 1e-9 * 5e8_f64.powf(f64::from(i) / 2000.0));
    for angle in sweep.chain([0.031249, 0.03125, 0.1249, 0.1251, 0.5]) {
        let phi = [2.0, -3.0, 6.0].map(|component| angle * component / 7.0);
        let rotation = Vec3::from_rows(phi.map(|component| [component]));
        let expected = reference(phi);
        for (actual, expected) in [
            (So3::left_jacobian(&rotation), expected),
            (So3::left_jacobian_inverse(&rotation), inverse(expected)),
        ] {
            let rows = actual.unwrap().into_rows();
            for (actual, expected) in rows.iter().flatten().zip(expected.iter().flatten()) {
                let error = (actual - expected).abs();
                assert!(error <= 1e-14, "angle {angle:e}, error {error:e}");
            }
        }
    }
}

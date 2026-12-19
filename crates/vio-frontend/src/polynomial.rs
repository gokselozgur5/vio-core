//! Arithmetic for the cubic essential matrix constraints.

pub(super) type Linear = [f64; 4];
pub(super) type Cubic = [f64; 20];

// Homogeneous monomials in x, y, z, w. Setting w = 1 leaves the ten
// cubics in x, y, z followed by the quotient basis of lower degrees.
pub(super) const MONOMIALS: [[usize; 3]; 20] = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
    [0, 0, 2],
    [0, 1, 2],
    [1, 1, 2],
    [0, 2, 2],
    [1, 2, 2],
    [2, 2, 2],
    [0, 0, 3],
    [0, 1, 3],
    [1, 1, 3],
    [0, 2, 3],
    [1, 2, 3],
    [2, 2, 3],
    [0, 3, 3],
    [1, 3, 3],
    [2, 3, 3],
    [3, 3, 3],
];

pub(super) fn add_product(out: &mut Cubic, scale: f64, a: Linear, b: Linear, c: Linear) {
    for (i, x) in a.into_iter().enumerate() {
        for (j, y) in b.into_iter().enumerate() {
            for (k, z) in c.into_iter().enumerate() {
                let mut indices = [i, j, k];
                indices.sort_unstable();
                if let Some(index) = MONOMIALS.iter().position(|&powers| powers == indices) {
                    out[index] += scale * x * y * z;
                }
            }
        }
    }
}

fn evaluate(coefficients: &[f64], x: f64) -> f64 {
    coefficients
        .iter()
        .rev()
        .fold(0.0, |value, &c| value * x + c)
}

fn bisect(coefficients: &[f64], mut left: f64, mut right: f64) -> f64 {
    let sign = evaluate(coefficients, left).is_sign_negative();
    for _ in 0..52 {
        let middle = (left + right) * 0.5;
        let value = evaluate(coefficients, middle);
        if value == 0.0 {
            return middle;
        }
        if value.is_sign_negative() == sign {
            left = middle;
        } else {
            right = middle;
        }
    }
    (left + right) * 0.5
}

fn append(roots: &mut [f64; 10], count: &mut usize, root: f64) {
    if *count < roots.len() && (*count == 0 || (root - roots[*count - 1]).abs() > 1e-12) {
        roots[*count] = root;
        *count += 1;
    }
}

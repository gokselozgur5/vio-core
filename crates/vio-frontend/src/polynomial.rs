//! Arithmetic for the cubic essential matrix constraints.

pub(super) type Linear = [f64; 4];
pub(super) type Cubic = [f64; 20];

// Homogeneous monomials in x, y, z, w. Setting w = 1 leaves the ten
// cubics in x, y, z followed by the quotient basis of lower degrees.
const MONOMIALS: [[usize; 3]; 20] = [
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

const fn product_indices() -> [[[usize; 4]; 4]; 4] {
    let mut table = [[[0; 4]; 4]; 4];
    let mut index = 0;
    while index < MONOMIALS.len() {
        let [a, b, c] = MONOMIALS[index];
        table[a][b][c] = index;
        table[a][c][b] = index;
        table[b][a][c] = index;
        table[b][c][a] = index;
        table[c][a][b] = index;
        table[c][b][a] = index;
        index += 1;
    }
    table
}

const PRODUCT_INDICES: [[[usize; 4]; 4]; 4] = product_indices();

pub(super) fn add_product(out: &mut Cubic, scale: f64, a: Linear, b: Linear, c: Linear) {
    for (i, x) in a.into_iter().enumerate() {
        for (j, y) in b.into_iter().enumerate() {
            for (k, z) in c.into_iter().enumerate() {
                out[PRODUCT_INDICES[i][j][k]] += scale * x * y * z;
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

/// Isolates real roots between derivative roots, where the polynomial is monotone.
/// The interval covers any projective solution whose largest coordinate is fixed to one.
pub(super) fn real_roots(coefficients: &[f64]) -> ([f64; 10], usize) {
    const LIMIT: f64 = 1.01;
    let mut roots = [0.0; 10];
    let degree = coefficients.len() - 1;
    if degree == 0 || !coefficients.iter().all(|c| c.is_finite()) {
        return (roots, 0);
    }
    let mut derivative = [0.0; 10];
    for (i, (&c, out)) in coefficients[1..].iter().zip(&mut derivative).enumerate() {
        *out = (i + 1) as f64 * c;
    }
    let (critical, size) = real_roots(&derivative[..degree]);
    let mut count = 0;
    let mut left = -LIMIT;
    let mut value = evaluate(coefficients, left);
    for right in critical[..size]
        .iter()
        .copied()
        .chain(core::iter::once(LIMIT))
    {
        let next = evaluate(coefficients, right);
        if value == 0.0 {
            append(&mut roots, &mut count, left);
        } else if next != 0.0 && value.is_sign_negative() != next.is_sign_negative() {
            append(&mut roots, &mut count, bisect(coefficients, left, right));
        }
        left = right;
        value = next;
    }
    if value == 0.0 {
        append(&mut roots, &mut count, left);
    }
    (roots, count)
}

#[cfg(test)]
mod tests {
    use super::real_roots;

    #[test]
    fn isolates_real_roots_in_order_and_discards_other_roots() {
        // (z - 1/2)(z + 1/4)(z - 2)(z^2 + 1)
        let (roots, count) = real_roots(&[0.25, 0.375, -2.0, 1.375, -2.25, 1.0]);
        assert_eq!(count, 2);
        assert!((roots[0] + 0.25).abs() < 1e-12);
        assert!((roots[1] - 0.5).abs() < 1e-12);
    }
}

use crate::polynomial::{add_product, Cubic, Linear};

/// Expands det(E) and the nine entries of 2 E E^T E - trace(E E^T) E.
pub(super) fn constraints(e: &[[Linear; 3]; 3]) -> [Cubic; 10] {
    let mut equations = [[0.0; 20]; 10];
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        add_product(&mut equations[9], 1.0, e[0][i], e[1][j], e[2][k]);
        add_product(&mut equations[9], -1.0, e[0][i], e[1][k], e[2][j]);
    }
    for (index, equation) in equations[..9].iter_mut().enumerate() {
        let (row, col) = (index / 3, index % 3);
        for other in e {
            for (k, &entry) in other.iter().enumerate() {
                add_product(equation, 2.0, e[row][k], entry, other[col]);
                add_product(equation, -1.0, entry, entry, e[row][col]);
            }
        }
    }
    equations
}

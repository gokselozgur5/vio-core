use vio_backend::{NormalEquations, RobustLoss};

const RESIDUAL: [f64; 2] = [3.0, 4.0];
const IDENTITY: [[f64; 2]; 2] = [[1.0, 0.0], [0.0, 1.0]];

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

fn norm(residual: [f64; 2]) -> f64 {
    (residual[0] * residual[0] + residual[1] * residual[1]).sqrt()
}

fn rotate(residual: [f64; 2]) -> [f64; 2] {
    let cosine = 4.0 / 5.0;
    let sine = 3.0 / 5.0;
    [
        cosine * residual[0] - sine * residual[1],
        sine * residual[0] + cosine * residual[1],
    ]
}

#[test]
fn rotation_preserves_two_component_residual_norm() {
    let rotated = rotate(RESIDUAL);
    close(norm(RESIDUAL), 5.0);
    close(norm(rotated), 5.0);
    close(rotated[0], 0.0);
    close(rotated[1], 5.0);
}

fn equations(loss: RobustLoss, residual: [f64; 2]) -> NormalEquations<2> {
    let mut normal = NormalEquations::default();
    normal.add_block(loss, &residual, &IDENTITY).unwrap();
    normal
}

fn huber_cost(scale: f64, radius: f64) -> f64 {
    if radius <= scale {
        (0.5 * radius) * radius
    } else {
        scale * (radius - 0.5 * scale)
    }
}

fn huber_gradient(scale: f64, residual: [f64; 2]) -> [f64; 2] {
    let radius = norm(residual);
    if radius == 0.0 || radius <= scale {
        residual
    } else {
        let weight = scale / radius;
        [weight * residual[0], weight * residual[1]]
    }
}

#[test]
fn vector_huber_keeps_loss_and_rotates_the_gradient() {
    let loss = RobustLoss::Huber { scale: 2.0 };
    let rotated = rotate(RESIDUAL);
    let before = equations(loss, RESIDUAL);
    let after = equations(loss, rotated);
    close(before.cost, huber_cost(2.0, 5.0));
    close(after.cost, before.cost);
    let gradient = huber_gradient(2.0, RESIDUAL);
    let expected = rotate(gradient);
    close(before.gradient[0], gradient[0]);
    close(before.gradient[1], gradient[1]);
    close(after.gradient[0], expected[0]);
    close(after.gradient[1], expected[1]);
}

fn axis_huber_cost(scale: f64, residual: [f64; 2]) -> f64 {
    huber_cost(scale, residual[0].abs()) + huber_cost(scale, residual[1].abs())
}

#[test]
fn independent_axis_clipping_changes_cost_under_rotation() {
    let scale = 2.0;
    let rotated = rotate(RESIDUAL);
    let vector = huber_cost(scale, 5.0);
    close(axis_huber_cost(scale, RESIDUAL), 10.0);
    close(axis_huber_cost(scale, rotated), 8.0);
    close(vector, 8.0);
    let loss = RobustLoss::Huber { scale };
    let before = equations(loss, RESIDUAL);
    let after = equations(loss, rotated);
    close(before.cost, vector);
    close(after.cost, vector);
    close(before.hessian[0][0], 0.4);
    close(before.hessian[1][1], 0.4);
    close(before.hessian[0][1], 0.0);
    close(after.hessian[0][0], 0.4);
    close(after.hessian[1][1], 0.4);
}

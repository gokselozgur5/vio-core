#![forbid(unsafe_code)]

use vio_backend::{NavigationState, NormalEquations, RobustLoss};
use vio_math::{Se3, Vec3, VioError};

const LOSS: RobustLoss = RobustLoss::Huber { scale: 1.0 };

fn relative_batch(points: [NavigationState; 2]) -> Result<NormalEquations<30>, VioError> {
    let rows = std::array::from_fn(|axis| {
        let mut row = [0.0; 30];
        for (frame, point) in points.iter().enumerate() {
            let sign = if frame == 0 { -1.0 } else { 1.0 };
            let [[x], [y], _] = point.pose.trans.into_rows();
            let [[vx], [vy], _] = point.velocity.into_rows();
            // Subtract the motion induced by unit world yaw before differencing.
            let yaw_correction = [y, -x, 0.0, 0.0, 0.0, 0.0, vy, -vx];
            row[15 * frame + axis] = sign;
            row[15 * frame + 5] += sign * yaw_correction.get(axis).copied().unwrap_or(0.0);
        }
        row
    });
    let mut batch = NormalEquations::default();
    batch.add_block(LOSS, &[0.0; 15], &rows)?;
    for axis in [3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14] {
        let mut row = [0.0; 30];
        row[axis] = 1.0;
        let [[vx], [vy], _] = points[0].velocity.into_rows();
        row[5] = match axis {
            6 => vy,
            7 => -vx,
            _ => 0.0,
        };
        batch.add_block(LOSS, &[0.0], &[row])?;
    }
    Ok(batch)
}

fn state(index: usize) -> NavigationState {
    let t = index as f64;
    NavigationState {
        pose: Se3 {
            trans: Vec3::from_rows([[0.4 * t], [0.2 * t * t], [-0.1 * t]]),
            ..Se3::identity()
        },
        velocity: Vec3::from_rows([[0.4], [0.4 * t], [-0.1]]),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

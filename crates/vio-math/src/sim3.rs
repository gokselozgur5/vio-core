use crate::{Scalar, So3, Vec3};

/// A similarity acting on column vectors as `scale * rot * point + trans`.
///
/// Apply a right perturbation as `sim.compose(&Sim3::exp(&delta)?)`, where
/// `delta = [rho_x, rho_y, rho_z, theta_x, theta_y, theta_z, sigma]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sim3<T: Scalar> {
    pub scale: T,
    pub rot: So3<T>,
    pub trans: Vec3<T>,
}

impl<T: Scalar + From<u8>> Sim3<T> {
    /// Returns the identity similarity.
    pub fn identity() -> Self {
        Self {
            scale: T::ONE,
            rot: So3::identity(),
            trans: Vec3::zeros(),
        }
    }
}

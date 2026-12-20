use vio_imu::MotionSample;
use vio_math::{Scalar, So3, Vec3};

use crate::{
    initialize_dynamic, initialize_stationary, DynamicError, DynamicEstimate, DynamicInterval,
    StationaryError, StationaryEstimate, StationaryThresholds,
};

fn stationary_open(error: StationaryError) -> bool {
    matches!(
        error,
        StationaryError::InsufficientSupport | StationaryError::MotionDetected
    )
}

fn samples_are_finite<T: Scalar + Into<f64>>(samples: &[MotionSample<T>]) -> bool {
    samples.iter().all(|sample| {
        [sample.acceleration, sample.angular_velocity]
            .into_iter()
            .flat_map(|vector| vector.into_rows())
            .all(|[value]| value.into().is_finite())
    })
}

/// Why an observation history could not be classified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoverError {
    Stationary(StationaryError),
    Dynamic(DynamicError),
}

/// A successful visual-inertial initialization selected from an observation history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InitializationEvent {
    Stationary(StationaryEstimate),
    Dynamic(DynamicEstimate),
}

/// Remembers the first valid initialization mode.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InitializationHandover {
    event: Option<InitializationEvent>,
}

impl InitializationHandover {
    pub const fn new() -> Self {
        Self { event: None }
    }

    /// Returns the selected initialization, if one has already been accepted.
    pub const fn event(&self) -> Option<InitializationEvent> {
        self.event
    }

    /// Accepts a stationary interval when the history is long enough and still.
    pub fn observe_stationary<T: Scalar + Into<f64>>(
        &mut self,
        samples: &[MotionSample<T>],
        limits: &StationaryThresholds,
    ) -> Result<Option<InitializationEvent>, HandoverError> {
        if self.event.is_some() {
            return Ok(None);
        }
        match initialize_stationary(samples, limits) {
            Ok(estimate) => {
                let event = InitializationEvent::Stationary(estimate);
                self.event = Some(event);
                Ok(Some(event))
            }
            Err(error) if stationary_open(error) => {
                if samples_are_finite(samples) {
                    Ok(None)
                } else {
                    Err(HandoverError::Stationary(
                        StationaryError::NonFiniteMeasurement,
                    ))
                }
            }
            Err(error) => Err(HandoverError::Stationary(error)),
        }
    }

    /// Accepts an excited trajectory when scale and gravity are observable.
    pub fn observe_dynamic(
        &mut self,
        positions: &[Vec3<f64>],
        intervals: &[DynamicInterval],
        initial_rotation: So3<f64>,
        velocities: &mut [Vec3<f64>],
    ) -> Result<Option<InitializationEvent>, HandoverError> {
        if self.event.is_some() {
            return Ok(None);
        }
        match initialize_dynamic(positions, intervals, initial_rotation, velocities) {
            Ok(estimate) => {
                let event = InitializationEvent::Dynamic(estimate);
                self.event = Some(event);
                Ok(Some(event))
            }
            Err(DynamicError::Unobservable) => Ok(None),
            Err(error) => Err(HandoverError::Dynamic(error)),
        }
    }

    /// Tries stationary alignment first, then excited metric alignment.
    pub fn observe<T: Scalar + Into<f64>>(
        &mut self,
        samples: &[MotionSample<T>],
        limits: &StationaryThresholds,
        positions: &[Vec3<f64>],
        intervals: &[DynamicInterval],
        initial_rotation: So3<f64>,
        velocities: &mut [Vec3<f64>],
    ) -> Result<Option<InitializationEvent>, HandoverError> {
        if let Some(event) = self.observe_stationary(samples, limits)? {
            return Ok(Some(event));
        }
        if self.event.is_some() {
            return Ok(None);
        }
        self.observe_dynamic(positions, intervals, initial_rotation, velocities)
    }
}

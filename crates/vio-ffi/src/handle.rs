use vio_backend::{KeyframeWindow, NavigationState, WindowError};

/// Opaque estimator state. A new estimator has an empty keyframe window.
#[derive(Default)]
pub struct VioEstimator {
    window: KeyframeWindow<1, f64>,
}

impl VioEstimator {
    /// Replaces the initial frame, preserving the current window on error.
    pub fn initialize(&mut self, state: NavigationState<f64>) -> Result<(), WindowError> {
        let mut window = KeyframeWindow::new();
        window.insert(state)?;
        self.window = window;
        Ok(())
    }

    /// Clears the initial frame while retaining the estimator.
    pub fn reset(&mut self) {
        self.window = KeyframeWindow::new();
    }
}

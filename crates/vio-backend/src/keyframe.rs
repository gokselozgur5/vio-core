/// Identifies a frame in the window that issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHandle {
    pub(crate) slot: usize,
    pub(crate) generation: u64,
}

use std::{fs, path::Path};

/// True when `library` was built with the `panic-injection` feature.
pub fn has_panic_hook(library: &Path) -> bool {
    let text = b"injected panic at estimator entry";
    let bytes = fs::read(library).unwrap();
    bytes.windows(text.len()).any(|window| window == text)
}

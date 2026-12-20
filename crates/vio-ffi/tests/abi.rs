#![forbid(unsafe_code)]
#![cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]

use std::{env, fs, mem::size_of, path::PathBuf, process::Command};
use vio_ffi::VioStatus;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn built_library() -> PathBuf {
    let executable = env::current_exe().unwrap();
    let output = executable.parent().unwrap();
    let name = format!("libvio_ffi{}", env::consts::DLL_SUFFIX);
    let is_file = |path: &PathBuf| fs::symlink_metadata(path).is_ok_and(|m| m.is_file());
    if output.ends_with("deps") {
        let library = output.join(name);
        assert!(is_file(&library), "missing built library: {library:?}");
        return library;
    }
    let package = output.parent().and_then(std::path::Path::parent).unwrap();
    assert!(output.ends_with("out") && package.ends_with("build/vio-ffi"));
    let libraries: Vec<_> = fs::read_dir(package)
        .unwrap()
        .map(|entry| entry.unwrap().path().join("out").join(&name))
        .filter(is_file)
        .collect();
    assert_eq!(libraries.len(), 1, "expected one built library: {libraries:?}");
    libraries.into_iter().next().unwrap()
}

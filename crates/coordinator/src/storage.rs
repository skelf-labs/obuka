//! Storage initialization and management.

use anyhow::Result;
use std::fs;
use std::path::Path;
use tracing::info;

/// Initialize storage directory.
pub fn init_storage(data_dir: &str) -> Result<()> {
    let path = Path::new(data_dir);

    if path.exists() {
        info!(path = %data_dir, "Storage directory already exists");
    } else {
        fs::create_dir_all(path)?;
        info!(path = %data_dir, "Created storage directory");
    }

    // Create subdirectories
    let subdirs = ["raft", "plans", "topologies", "calibration", "runs"];
    for subdir in subdirs {
        let subpath = path.join(subdir);
        if !subpath.exists() {
            fs::create_dir_all(&subpath)?;
            info!(path = %subpath.display(), "Created subdirectory");
        }
    }

    Ok(())
}

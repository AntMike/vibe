use std::{
    fs,
    path::{Path, PathBuf},
};

pub const LOG_FILENAME_PREFIX: &str = "log";
pub const LOG_FILENAME_SUFFIX: &str = ".txt";
pub const DEFAULT_LOG_DIRECTIVE: &str = "vibe=DEBUG";
pub const STORE_FILENAME: &str = "app_config.json";
pub const DOCUMENTS_SUBFOLDER: &str = "Vibe";

/// `tauri-plugin-store` overwrites the file in place and loads one it cannot parse as empty, so a
/// power cut during a save resets every setting at the next save. Run this before the store first
/// reads the file: a file that parses is copied to `.bak`; one that does not is moved aside and the
/// `.bak` copy is put back. Returns where an unreadable file was moved, for the log.
pub fn guard_store_file(path: &Path) -> std::io::Result<Option<PathBuf>> {
    if !path.exists() {
        return Ok(None);
    }
    let backup = path.with_extension("json.bak");
    if parses(path) {
        fs::copy(path, &backup)?;
        return Ok(None);
    }
    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
    let corrupt = path.with_extension(format!("json.corrupt-{stamp}"));
    fs::rename(path, &corrupt)?;
    if parses(&backup) {
        fs::copy(&backup, path)?;
    }
    Ok(Some(corrupt))
}

fn parses(path: &Path) -> bool {
    fs::read(path).is_ok_and(|bytes| serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(&bytes).is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_store_file_restores_last_good_copy() {
        let dir = std::env::temp_dir().join(format!("vibe-guard-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(STORE_FILENAME);

        // Missing file: nothing to do.
        assert!(guard_store_file(&path).unwrap().is_none());

        // Good file: backed up, left alone.
        fs::write(&path, r#"{"a":1}"#).unwrap();
        assert!(guard_store_file(&path).unwrap().is_none());
        assert_eq!(fs::read_to_string(path.with_extension("json.bak")).unwrap(), r#"{"a":1}"#);

        // Truncated file (what a power cut leaves): moved aside, backup restored.
        fs::write(&path, b"\0\0\0").unwrap();
        let corrupt = guard_store_file(&path).unwrap().expect("moved aside");
        assert_eq!(fs::read(&corrupt).unwrap(), b"\0\0\0");
        assert_eq!(fs::read_to_string(&path).unwrap(), r#"{"a":1}"#);

        fs::remove_dir_all(&dir).unwrap();
    }
}

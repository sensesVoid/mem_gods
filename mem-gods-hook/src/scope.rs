use std::path::{Path, PathBuf};
use std::process::Command;

pub fn resolve_scope(cwd: &Path, override_dir: Option<&str>) -> PathBuf {
    if let Some(dir) = override_dir {
        if !dir.trim().is_empty() {
            let p = Path::new(dir.trim());
            if p.is_absolute() {
                return p.to_path_buf();
            }
            return cwd.join(p);
        }
    }

    if let Ok(output) = Command::new("git")
        .args([
            "-C",
            cwd.to_str().unwrap_or("."),
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ])
        .output()
    {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            let git_dir = PathBuf::from(text.trim());
            if let Some(parent) = git_dir.parent() {
                return parent.to_path_buf();
            }
        }
    }

    cwd.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn scope_prefers_an_explicit_override() {
        let cwd = tempdir().unwrap();
        let abs = tempdir().unwrap();
        assert_eq!(
            resolve_scope(cwd.path(), Some(abs.path().to_str().unwrap())),
            abs.path().to_path_buf(),
        );
        assert_eq!(
            resolve_scope(cwd.path(), Some("rel")),
            cwd.path().join("rel"),
        );
    }

    #[test]
    fn scope_falls_back_to_cwd_outside_a_repository() {
        let dir = tempdir().unwrap();
        assert_eq!(resolve_scope(dir.path(), None), dir.path().to_path_buf());
    }

    #[test]
    fn scope_uses_the_repository_root_inside_one() {
        let dir = tempdir().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        std::process::Command::new("git")
            .args(["init", "-q", repo.to_str().unwrap()])
            .status()
            .unwrap();
        let sub = repo.join("sub");
        fs::create_dir_all(&sub).unwrap();
        assert_eq!(resolve_scope(&sub, None), repo);
    }
}

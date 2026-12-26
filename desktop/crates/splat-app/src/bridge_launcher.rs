//! Optional auto-launcher for a local Python/CUDA `splat_studio` backend server.
//!
//! Spawns `uvicorn splat_studio.server:app` strictly for loopback `http://` URLs
//! when a local repository and Python/`.venv` or `uv` runtime are present, without
//! affecting standalone installs or touching externally-started servers.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::Mutex;

const DEFAULT_BRIDGE_PORT: u16 = 8765;
const MAX_ANCESTOR_LEVELS: usize = 6;
const LOG_TAIL_MAX_CHARS: usize = 600;
#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Parsed loopback host and port suitable for local backend spawning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalBridgeTarget {
    pub host: String,
    pub port: u16,
}

/// Concrete command specification to start `splat_studio.server:app`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendLaunchSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub working_dir: PathBuf,
}

/// Manages a single Python/CUDA bridge child process owned by this app instance.
#[derive(Debug, Default)]
pub struct ManagedBridgeProcess(Mutex<Option<Child>>);

impl ManagedBridgeProcess {
    /// Spawn `spec` if no managed child process is already running.
    pub fn spawn(&self, spec: &BackendLaunchSpec, log_path: &Path) -> Result<(), String> {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(child) = guard.as_mut() {
            match child.try_wait() {
                Ok(None) => return Ok(()),
                Ok(Some(_)) | Err(_) => {
                    *guard = None;
                }
            }
        }

        let (stdout, stderr) = open_log_stdio(log_path);
        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args)
            .current_dir(&spec.working_dir)
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(stderr);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let child = cmd.spawn().map_err(|e| {
            format!(
                "Failed to start local Python backend ({}): {e}",
                spec.program.display()
            )
        })?;
        *guard = Some(child);
        Ok(())
    }

    /// Return `Some(status)` if the managed child has exited (clearing the slot).
    pub fn try_exit_status(&self) -> Option<ExitStatus> {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let child = guard.as_mut()?;
        match child.try_wait() {
            Ok(Some(status)) => {
                *guard = None;
                Some(status)
            }
            Ok(None) => None,
            Err(_) => {
                *guard = None;
                None
            }
        }
    }

    /// Terminate the managed child process if one was spawned by this app instance.
    pub fn stop(&self) {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ManagedBridgeProcess {
    fn drop(&mut self) {
        self.stop();
    }
}

fn open_log_stdio(log_path: &Path) -> (Stdio, Stdio) {
    if let Some(parent) = log_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    match File::create(log_path) {
        Ok(out_file) => {
            let err = out_file
                .try_clone()
                .map(Stdio::from)
                .unwrap_or_else(|_| Stdio::null());
            (Stdio::from(out_file), err)
        }
        Err(_) => (Stdio::null(), Stdio::null()),
    }
}

/// Parse an `http://` loopback URL into `(host, port)`, returning `None` for remote or invalid URLs.
pub fn parse_local_bridge_target(url: &str) -> Option<LocalBridgeTarget> {
    let trimmed = url.trim().trim_end_matches('/');
    let rest = trimmed.strip_prefix("http://")?;
    let authority = rest.split('/').next()?;
    if authority.is_empty() || authority.contains('@') || authority.contains('?') {
        return None;
    }

    let (host_raw, port) = if let Some(after_open) = authority.strip_prefix('[') {
        let (ipv6, tail) = after_open.split_once(']')?;
        let port = if tail.is_empty() {
            DEFAULT_BRIDGE_PORT
        } else {
            let port_str = tail.strip_prefix(':')?;
            port_str.parse::<u16>().ok()?
        };
        (ipv6, port)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        let port = port_str.parse::<u16>().ok()?;
        (h, port)
    } else {
        (authority, DEFAULT_BRIDGE_PORT)
    };

    if port == 0 {
        return None;
    }

    let host_lower = host_raw.to_ascii_lowercase();
    let is_loopback = matches!(host_lower.as_str(), "127.0.0.1" | "localhost" | "::1");
    if !is_loopback {
        return None;
    }

    Some(LocalBridgeTarget {
        host: if host_lower == "localhost" {
            host_lower
        } else {
            host_raw.to_string()
        },
        port,
    })
}

/// Return `true` if `dir` looks like a `splat_studio` backend repository root.
pub fn is_valid_backend_root(dir: &Path) -> bool {
    dir.join("splat_studio").join("server.py").is_file()
}

/// Resolve the local `splat_studio` repository root directory, if present on disk.
pub fn resolve_python_backend_root(explicit_dir: Option<&Path>) -> Option<PathBuf> {
    let env_root = std::env::var_os("SPLAT_STUDIO_ROOT").map(PathBuf::from);
    let exe_path = std::env::current_exe().ok();
    let cwd = std::env::current_dir().ok();
    let compile_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..");
    resolve_python_backend_root_from(
        explicit_dir,
        env_root.as_deref(),
        exe_path.as_deref(),
        cwd.as_deref(),
        Some(compile_root.as_path()),
    )
}

fn resolve_python_backend_root_from(
    explicit_dir: Option<&Path>,
    env_root: Option<&Path>,
    exe_path: Option<&Path>,
    cwd: Option<&Path>,
    compile_root: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(dir) = explicit_dir.filter(|p| !p.as_os_str().is_empty()) {
        if is_valid_backend_root(dir) {
            return Some(dir.to_path_buf());
        }
    }
    if let Some(dir) = env_root.filter(|p| !p.as_os_str().is_empty()) {
        if is_valid_backend_root(dir) {
            return Some(dir.to_path_buf());
        }
    }
    for start in [exe_path.and_then(Path::parent), cwd].into_iter().flatten() {
        let mut cur = Some(start);
        for _ in 0..MAX_ANCESTOR_LEVELS {
            let Some(dir) = cur else {
                break;
            };
            if is_valid_backend_root(dir) {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    if let Some(dir) = compile_root {
        if is_valid_backend_root(dir) {
            return Some(dir.to_path_buf());
        }
    }
    None
}

/// Resolve the command line used to launch `splat_studio.server:app` from `root`.
pub fn resolve_backend_launch_spec(
    root: &Path,
    target: &LocalBridgeTarget,
) -> Option<BackendLaunchSpec> {
    let port_str = target.port.to_string();
    #[cfg(target_os = "windows")]
    let venv_python = root.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(target_os = "windows"))]
    let venv_python = root.join(".venv").join("bin").join("python");

    if venv_python.is_file() {
        return Some(BackendLaunchSpec {
            program: venv_python,
            args: vec![
                "-m".to_string(),
                "uvicorn".to_string(),
                "splat_studio.server:app".to_string(),
                "--host".to_string(),
                target.host.clone(),
                "--port".to_string(),
                port_str,
            ],
            working_dir: root.to_path_buf(),
        });
    }

    if root.join("pyproject.toml").is_file() {
        if let Some(uv_exe) = find_uv_executable() {
            return Some(BackendLaunchSpec {
                program: uv_exe,
                args: vec![
                    "run".to_string(),
                    "--no-sync".to_string(),
                    "python".to_string(),
                    "-m".to_string(),
                    "uvicorn".to_string(),
                    "splat_studio.server:app".to_string(),
                    "--host".to_string(),
                    target.host.clone(),
                    "--port".to_string(),
                    port_str,
                ],
                working_dir: root.to_path_buf(),
            });
        }
    }

    None
}

fn find_uv_executable() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    let exe_name = "uv.exe";
    #[cfg(not(target_os = "windows"))]
    let exe_name = "uv";

    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    #[cfg(target_os = "windows")]
    let home = std::env::var_os("USERPROFILE").map(PathBuf::from);
    #[cfg(not(target_os = "windows"))]
    let home = std::env::var_os("HOME").map(PathBuf::from);

    if let Some(home_dir) = home {
        for sub in [
            home_dir.join(".local").join("bin").join(exe_name),
            home_dir.join(".cargo").join("bin").join(exe_name),
        ] {
            if sub.is_file() {
                return Some(sub);
            }
        }
    }
    None
}

/// Read the last `max_lines` non-empty lines from `log_path` (capped for UI display).
pub fn read_log_tail(log_path: &Path, max_lines: usize) -> Option<String> {
    if max_lines == 0 {
        return None;
    }
    let content = fs::read_to_string(log_path).ok()?;
    let lines: Vec<&str> = content
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .collect();
    if lines.is_empty() {
        return None;
    }
    let start = lines.len().saturating_sub(max_lines);
    let joined = lines[start..].join("\n");
    if joined.len() <= LOG_TAIL_MAX_CHARS {
        return Some(joined);
    }
    let mut cut = joined.len() - LOG_TAIL_MAX_CHARS;
    while cut < joined.len() && !joined.is_char_boundary(cut) {
        cut += 1;
    }
    Some(joined[cut..].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_suffix() -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        format!("{}_{}_{}", std::process::id(), nanos, n)
    }

    fn make_backend_fixture(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("splat_bridge_launcher_{name}_{}", unique_suffix()));
        fs::create_dir_all(dir.join("splat_studio")).unwrap();
        fs::write(dir.join("splat_studio").join("server.py"), "# stub\n").unwrap();
        dir
    }

    #[test]
    fn parse_local_bridge_target_accepts_loopback_and_rejects_remote() {
        assert_eq!(
            parse_local_bridge_target("http://127.0.0.1:8765"),
            Some(LocalBridgeTarget {
                host: "127.0.0.1".to_string(),
                port: 8765,
            })
        );
        assert_eq!(
            parse_local_bridge_target("  http://LOCALHOST/  "),
            Some(LocalBridgeTarget {
                host: "localhost".to_string(),
                port: 8765,
            })
        );
        assert_eq!(
            parse_local_bridge_target("http://[::1]:9000/api/status"),
            Some(LocalBridgeTarget {
                host: "::1".to_string(),
                port: 9000,
            })
        );
        assert_eq!(
            parse_local_bridge_target("http://[::1]"),
            Some(LocalBridgeTarget {
                host: "::1".to_string(),
                port: 8765,
            })
        );
        assert_eq!(parse_local_bridge_target("https://127.0.0.1:8765"), None);
        assert_eq!(parse_local_bridge_target("http://192.168.1.5:8765"), None);
        assert_eq!(parse_local_bridge_target("http://example.com:8765"), None);
        assert_eq!(parse_local_bridge_target("http://127.0.0.1:0"), None);
        assert_eq!(parse_local_bridge_target("http://127.0.0.1:abc"), None);
        assert_eq!(parse_local_bridge_target("not-a-url"), None);
    }

    #[test]
    fn resolve_python_backend_root_honors_priority_and_skips_invalid() {
        let base = std::env::temp_dir().join(format!("splat_root_prio_{}", unique_suffix()));
        let invalid = base.join("invalid");
        fs::create_dir_all(&invalid).unwrap();
        let explicit = make_backend_fixture("explicit");
        let env_dir = make_backend_fixture("env");
        let repo = make_backend_fixture("repo");
        let nested_exe = repo
            .join("desktop")
            .join("target")
            .join("release")
            .join("splat-studio.exe");
        fs::create_dir_all(nested_exe.parent().unwrap()).unwrap();
        let compile = make_backend_fixture("compile");

        assert_eq!(
            resolve_python_backend_root_from(
                Some(&explicit),
                Some(&env_dir),
                Some(&nested_exe),
                Some(&invalid),
                Some(&compile)
            ),
            Some(explicit.clone())
        );
        assert_eq!(
            resolve_python_backend_root_from(
                Some(&invalid),
                Some(&env_dir),
                Some(&nested_exe),
                Some(&invalid),
                Some(&compile)
            ),
            Some(env_dir.clone())
        );
        assert_eq!(
            resolve_python_backend_root_from(
                None,
                Some(&invalid),
                Some(&nested_exe),
                Some(&invalid),
                Some(&compile)
            ),
            Some(repo.clone())
        );
        assert_eq!(
            resolve_python_backend_root_from(
                None,
                None,
                Some(&invalid),
                Some(&invalid),
                Some(&compile)
            ),
            Some(compile.clone())
        );
        assert_eq!(
            resolve_python_backend_root_from(None, None, Some(&invalid), Some(&invalid), None),
            None
        );

        for d in [base, explicit, env_dir, repo, compile] {
            let _ = fs::remove_dir_all(d);
        }
    }

    #[test]
    fn resolve_backend_launch_spec_prefers_venv_python() {
        let repo = make_backend_fixture("venv");
        #[cfg(target_os = "windows")]
        let py = repo.join(".venv").join("Scripts").join("python.exe");
        #[cfg(not(target_os = "windows"))]
        let py = repo.join(".venv").join("bin").join("python");
        fs::create_dir_all(py.parent().unwrap()).unwrap();
        fs::write(&py, b"").unwrap();
        fs::write(repo.join("pyproject.toml"), "[project]\nname='splat'\n").unwrap();

        let target = LocalBridgeTarget {
            host: "127.0.0.1".to_string(),
            port: 8799,
        };
        let spec = resolve_backend_launch_spec(&repo, &target).expect("launch spec");
        assert_eq!(spec.program, py);
        assert_eq!(spec.working_dir, repo);
        assert_eq!(
            spec.args,
            vec![
                "-m",
                "uvicorn",
                "splat_studio.server:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8799"
            ]
        );
        let _ = fs::remove_dir_all(repo);
    }

    #[test]
    fn read_log_tail_returns_last_non_empty_lines() {
        let path = std::env::temp_dir().join(format!("splat_log_tail_{}.log", unique_suffix()));
        fs::write(&path, "line1\n\nline2\nline3\n   \nline4\n").unwrap();
        assert_eq!(read_log_tail(&path, 2).as_deref(), Some("line3\nline4"));
        assert_eq!(read_log_tail(&path, 0), None);
        let _ = fs::remove_file(path);
    }
}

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
struct ManagedBridgeInner {
    child: Option<ManagedChild>,
    closed: bool,
}

#[derive(Debug)]
struct ManagedChild {
    child: Child,
    #[cfg(target_os = "windows")]
    job: Option<WindowsProcessJob>,
}

#[cfg(target_os = "windows")]
struct WindowsProcessJob(windows::Win32::Foundation::HANDLE);

#[cfg(target_os = "windows")]
// SAFETY: A Win32 Job Object HANDLE can safely be sent and synchronized across threads.
unsafe impl Send for WindowsProcessJob {}
#[cfg(target_os = "windows")]
// SAFETY: Access is serialized through ManagedBridgeProcess's Mutex and exclusive Drop.
unsafe impl Sync for WindowsProcessJob {}

#[cfg(target_os = "windows")]
impl std::fmt::Debug for WindowsProcessJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("WindowsProcessJob").field(&self.0).finish()
    }
}

#[cfg(target_os = "windows")]
impl WindowsProcessJob {
    fn create_kill_on_close() -> Option<Self> {
        use std::ffi::c_void;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        // SAFETY: Passing None creates an anonymous job object with default security attributes.
        let handle = unsafe { CreateJobObjectW(None, None) }.ok()?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: `info` is valid for the size passed to SetInformationJobObject.
        let ok = unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast::<c_void>(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        }
        .is_ok();
        if !ok {
            // SAFETY: CloseHandle releases the newly created valid job handle on failure.
            let _ = unsafe { CloseHandle(handle) };
            return None;
        }
        Some(Self(handle))
    }

    fn assign_process(&self, child: &Child) -> bool {
        use std::os::windows::io::AsRawHandle;
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::JobObjects::AssignProcessToJobObject;

        let proc_handle = HANDLE(child.as_raw_handle());
        // SAFETY: Both `self.0` and `proc_handle` are valid open handles for the duration of the call.
        unsafe { AssignProcessToJobObject(self.0, proc_handle) }.is_ok()
    }

    fn terminate_and_close(&mut self) -> bool {
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        use windows::Win32::System::JobObjects::TerminateJobObject;

        if self.0.is_invalid() {
            return false;
        }
        // SAFETY: `self.0` is a valid job object handle owned exclusively by `self`.
        let terminated = unsafe { TerminateJobObject(self.0, 1) }.is_ok();
        // SAFETY: Release handle once and clear it so Drop never double-closes.
        let _ = unsafe { CloseHandle(self.0) };
        self.0 = HANDLE::default();
        terminated
    }
}

#[cfg(target_os = "windows")]
impl Drop for WindowsProcessJob {
    fn drop(&mut self) {
        let _ = self.terminate_and_close();
    }
}

fn terminate_managed_child(mut managed: ManagedChild) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;

        let pid = managed.child.id();
        let killed_via_job = managed
            .job
            .as_mut()
            .is_some_and(WindowsProcessJob::terminate_and_close);
        if !killed_via_job {
            let _ = Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .status();
        }
        let _ = managed.child.kill();
        let _ = managed.child.wait();
    }
    #[cfg(unix)]
    {
        let pgid = format!("-{}", managed.child.id());
        let _ = Command::new("kill")
            .args(["-TERM", &pgid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        for _ in 0..6 {
            match managed.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
                Err(_) => break,
            }
        }
        let _ = Command::new("kill")
            .args(["-KILL", &pgid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = managed.child.kill();
        let _ = managed.child.wait();
    }
    #[cfg(not(any(target_os = "windows", unix)))]
    {
        let _ = managed.child.kill();
        let _ = managed.child.wait();
    }
}

/// Manages a single Python/CUDA bridge child process owned by this app instance.
#[derive(Debug, Default)]
pub struct ManagedBridgeProcess(Mutex<ManagedBridgeInner>);

impl ManagedBridgeProcess {
    /// Spawn `spec` if no managed child process is already running and shutdown has not started.
    pub fn spawn(&self, spec: &BackendLaunchSpec, log_path: &Path) -> Result<(), String> {
        let mut inner = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            return Err("App is shutting down.".to_string());
        }
        if let Some(managed) = inner.child.as_mut() {
            match managed.child.try_wait() {
                Ok(None) => return Ok(()),
                Ok(Some(_)) | Err(_) => {
                    inner.child = None;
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
        let job = {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
            WindowsProcessJob::create_kill_on_close()
        };
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let child = cmd.spawn().map_err(|e| {
            format!(
                "Failed to start local Python backend ({}): {e}",
                spec.program.display()
            )
        })?;
        #[cfg(target_os = "windows")]
        let attached_job = job.filter(|j| j.assign_process(&child));
        inner.child = Some(ManagedChild {
            child,
            #[cfg(target_os = "windows")]
            job: attached_job,
        });
        Ok(())
    }

    /// Return `Some(status)` if the managed child has exited (clearing the slot).
    pub fn try_exit_status(&self) -> Option<ExitStatus> {
        let mut inner = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let managed = inner.child.as_mut()?;
        match managed.child.try_wait() {
            Ok(Some(status)) => {
                inner.child = None;
                Some(status)
            }
            Ok(None) => None,
            Err(_) => {
                inner.child = None;
                None
            }
        }
    }

    /// Terminate the managed child process tree while keeping future spawns allowed.
    pub fn stop(&self) {
        let managed = {
            let mut inner = self.0.lock().unwrap_or_else(|e| e.into_inner());
            inner.child.take()
        };
        if let Some(child) = managed {
            terminate_managed_child(child);
        }
    }

    /// Permanently shut down the managed backend process tree and prevent any future spawns.
    pub fn shutdown(&self) {
        let managed = {
            let mut inner = self.0.lock().unwrap_or_else(|e| e.into_inner());
            inner.closed = true;
            inner.child.take()
        };
        if let Some(child) = managed {
            terminate_managed_child(child);
        }
    }
}

impl Drop for ManagedBridgeProcess {
    fn drop(&mut self) {
        self.shutdown();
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

    #[cfg(target_os = "windows")]
    fn is_windows_pid_alive(pid: u32) -> bool {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };

        const STILL_ACTIVE: u32 = 259;
        // SAFETY: OpenProcess queries an arbitrary PID with limited read-only access.
        let Ok(handle) = (unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) })
        else {
            return false;
        };
        let mut exit_code = 0u32;
        // SAFETY: `handle` is valid and `exit_code` points to writable stack memory.
        let ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) }.is_ok();
        // SAFETY: Release the temporary process handle.
        let _ = unsafe { CloseHandle(handle) };
        ok && exit_code == STILL_ACTIVE
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn managed_bridge_shutdown_kills_entire_process_tree_and_blocks_respawn() {
        use std::os::windows::process::CommandExt;
        use std::time::{Duration, Instant};

        let suffix = unique_suffix();
        let pid_file = std::env::temp_dir().join(format!("splat_grandchild_{suffix}.pid"));
        let log_path = std::env::temp_dir().join(format!("splat_tree_{suffix}.log"));
        let escaped_pid = pid_file.to_string_lossy().replace('\'', "''");
        let script = format!(
            "$p = Start-Process powershell.exe -ArgumentList '-NoProfile','-NonInteractive','-Command','Start-Sleep -Seconds 60' -PassThru -WindowStyle Hidden; Set-Content -Path '{escaped_pid}' -Value $p.Id; Start-Sleep -Seconds 60"
        );
        let spec = BackendLaunchSpec {
            program: PathBuf::from("powershell.exe"),
            args: vec![
                "-NoProfile".to_string(),
                "-NonInteractive".to_string(),
                "-Command".to_string(),
                script,
            ],
            working_dir: std::env::temp_dir(),
        };

        let managed = ManagedBridgeProcess::default();
        managed.spawn(&spec, &log_path).expect("spawn parent");

        let deadline = Instant::now() + Duration::from_secs(10);
        let grandchild_pid = loop {
            if let Ok(text) = fs::read_to_string(&pid_file) {
                if let Ok(pid) = text.trim().parse::<u32>() {
                    break Some(pid);
                }
            }
            if Instant::now() >= deadline {
                break None;
            }
            std::thread::sleep(Duration::from_millis(100));
        };

        let Some(grandchild_pid) = grandchild_pid else {
            managed.shutdown();
            let _ = fs::remove_file(&pid_file);
            let _ = fs::remove_file(&log_path);
            panic!("timed out waiting for grandchild pid file");
        };

        let alive_before = is_windows_pid_alive(grandchild_pid);
        managed.shutdown();
        let dead_deadline = Instant::now() + Duration::from_secs(3);
        let mut alive_after = is_windows_pid_alive(grandchild_pid);
        while alive_after && Instant::now() < dead_deadline {
            std::thread::sleep(Duration::from_millis(100));
            alive_after = is_windows_pid_alive(grandchild_pid);
        }
        if alive_after {
            let _ = Command::new("taskkill")
                .args(["/PID", &grandchild_pid.to_string(), "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .status();
        }
        let _ = fs::remove_file(&pid_file);
        let _ = fs::remove_file(&log_path);

        assert!(
            alive_before,
            "expected grandchild PID {grandchild_pid} to be alive before shutdown"
        );
        assert!(
            !alive_after,
            "expected grandchild PID {grandchild_pid} to be terminated on shutdown"
        );
        assert!(managed.try_exit_status().is_none());
        assert!(
            managed.spawn(&spec, &log_path).is_err(),
            "expected spawn after shutdown to fail"
        );
    }
}

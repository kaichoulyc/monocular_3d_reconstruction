//! Resumable HTTPS model downloader with `.part` resume and SHA-256 verification.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reqwest::blocking::{Client, Response};
use reqwest::header::{CONTENT_TYPE, RANGE};
use reqwest::StatusCode;
use sha2::{Digest, Sha256};

use crate::manifest::ModelEntry;
use crate::{DownloadProgress, ModelError};

const IO_CHUNK_BYTES: usize = 64 * 1024;

/// Returns `<model_path>.part` while preserving the full model filename.
pub(crate) fn part_path_for(model_path: &Path) -> PathBuf {
    let mut os = OsString::from(model_path.as_os_str());
    os.push(".part");
    PathBuf::from(os)
}

/// Builds a blocking `reqwest` client with rustls-tls and per-operation connect/read timeouts.
///
/// Note: in `reqwest::blocking::ClientBuilder`, `.timeout(d)` applies per blocking operation (`send()` and each
/// `Response::read()` chunk) without imposing a total-transfer cap on multi-gigabyte streaming downloads, whereas
/// `reqwest::ClientBuilder::read_timeout` requires a Tokio reactor during `blocking::Response::read`.
pub(crate) fn build_http_client() -> Result<Client, ModelError> {
    build_http_client_with_read_timeout(Duration::from_secs(30))
}

fn build_http_client_with_read_timeout(read_timeout: Duration) -> Result<Client, ModelError> {
    Ok(Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(read_timeout)
        .user_agent("SplatStudio/0.1")
        .build()?)
}

/// Computes the lowercase hex SHA-256 digest of a file using streaming reads.
pub(crate) fn sha256_file(path: &Path) -> Result<String, ModelError> {
    let mut file = BufReader::new(File::open(path)?);
    let mut hasher = Sha256::new();
    hash_reader_into(&mut file, &mut hasher)?;
    Ok(hex::encode(hasher.finalize()))
}

fn hash_reader_into<R: Read>(reader: &mut R, hasher: &mut Sha256) -> Result<(), std::io::Error> {
    let mut buf = [0u8; IO_CHUNK_BYTES];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(())
}

/// Downloads a model from `url` with `.part` HTTP Range resume and streaming SHA-256 verification.
pub(crate) fn download_to_path(
    client: &Client,
    url: &str,
    entry: &ModelEntry,
    dest_path: &Path,
    progress: &dyn Fn(DownloadProgress),
    cancel: &AtomicBool,
) -> Result<(), ModelError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(ModelError::Cancelled);
    }

    if let Some(parent) = dest_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let part_path = part_path_for(dest_path);
    let mut existing_len = inspect_existing_part(&part_path, entry, dest_path, progress)?;
    if existing_len == Some(u64::MAX) {
        // `.part` already matched the full expected file and was promoted to `dest_path`.
        return Ok(());
    }
    let mut offset = existing_len.take().unwrap_or(0);

    let resp = send_get_with_range(client, url, offset)?;

    let resp = if resp.status() == StatusCode::RANGE_NOT_SATISFIABLE && offset > 0 {
        let _ = std::fs::remove_file(&part_path);
        offset = 0;
        send_get_with_range(client, url, 0)?
    } else {
        resp
    };

    if is_html_response(&resp) {
        let snippet = extract_html_snippet(&resp.text().unwrap_or_default());
        return Err(ModelError::UnexpectedHtmlResponse(snippet));
    }

    if !resp.status().is_success() {
        return Err(ModelError::HttpStatus {
            status: resp.status().as_u16(),
            url: resp.url().to_string(),
        });
    }

    stream_and_verify(resp, &part_path, dest_path, entry, offset, progress, cancel)
}

fn inspect_existing_part(
    part_path: &Path,
    entry: &ModelEntry,
    dest_path: &Path,
    progress: &dyn Fn(DownloadProgress),
) -> Result<Option<u64>, ModelError> {
    let Ok(meta) = std::fs::metadata(part_path) else {
        return Ok(Some(0));
    };
    let len = meta.len();
    if entry.bytes > 0 && len == entry.bytes {
        let digest = sha256_file(part_path)?;
        if digest.eq_ignore_ascii_case(&entry.sha256) {
            std::fs::rename(part_path, dest_path)?;
            progress(DownloadProgress {
                model: entry.id,
                downloaded_bytes: entry.bytes,
                total_bytes: entry.bytes,
            });
            return Ok(Some(u64::MAX));
        }
        std::fs::remove_file(part_path)?;
        return Ok(Some(0));
    }
    if entry.bytes > 0 && len > entry.bytes {
        std::fs::remove_file(part_path)?;
        return Ok(Some(0));
    }
    Ok(Some(len))
}

fn send_get_with_range(client: &Client, url: &str, offset: u64) -> Result<Response, ModelError> {
    let mut req = client.get(url);
    if offset > 0 {
        req = req.header(RANGE, format!("bytes={offset}-"));
    }
    Ok(req.send()?)
}

fn stream_and_verify(
    mut resp: Response,
    part_path: &Path,
    dest_path: &Path,
    entry: &ModelEntry,
    offset: u64,
    progress: &dyn Fn(DownloadProgress),
    cancel: &AtomicBool,
) -> Result<(), ModelError> {
    let resuming = offset > 0 && resp.status() == StatusCode::PARTIAL_CONTENT;

    let mut hasher = Sha256::new();
    let mut downloaded_bytes = 0u64;

    let mut file = if resuming {
        let mut existing = BufReader::new(File::open(part_path)?);
        hash_reader_into(&mut existing, &mut hasher)?;
        downloaded_bytes = offset;
        OpenOptions::new().append(true).open(part_path)?
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(part_path)?
    };

    let total_bytes = if entry.bytes > 0 {
        entry.bytes
    } else if resuming {
        offset.saturating_add(resp.content_length().unwrap_or(0))
    } else {
        resp.content_length().unwrap_or(0)
    };

    let mut buf = [0u8; IO_CHUNK_BYTES];
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = file.flush();
            return Err(ModelError::Cancelled);
        }
        let n = resp.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        downloaded_bytes = downloaded_bytes.saturating_add(n as u64);
        progress(DownloadProgress {
            model: entry.id,
            downloaded_bytes,
            total_bytes,
        });
    }

    file.flush()?;
    drop(file);

    let actual_sha = hex::encode(hasher.finalize());
    if !actual_sha.eq_ignore_ascii_case(&entry.sha256) {
        let _ = std::fs::remove_file(part_path);
        return Err(ModelError::ChecksumMismatch {
            model: entry.id,
            expected: entry.sha256.to_ascii_lowercase(),
            actual: actual_sha,
        });
    }

    std::fs::rename(part_path, dest_path)?;
    Ok(())
}

fn is_html_response(resp: &Response) -> bool {
    let Some(ct) = resp.headers().get(CONTENT_TYPE) else {
        return false;
    };
    let Ok(ct_str) = ct.to_str() else {
        return false;
    };
    let lower = ct_str.to_ascii_lowercase();
    lower.contains("text/html") || lower.contains("application/xhtml")
}

fn extract_html_snippet(html: &str) -> String {
    let collapsed: String = html.split_whitespace().collect::<Vec<_>>().join(" ");
    let truncated: String = collapsed.chars().take(160).collect();
    if truncated.is_empty() {
        "empty HTML response".to_string()
    } else {
        truncated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn part_path_appends_suffix_preserving_extension() {
        let p = part_path_for(Path::new("/models/birefnet.onnx"));
        assert_eq!(p, PathBuf::from("/models/birefnet.onnx.part"));
    }

    #[test]
    fn http_client_read_timeout_does_not_require_tokio_reactor() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind listener");
        let addr = listener.local_addr().expect("local addr");
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut req_buf = [0u8; 512];
            let _ = stream.read(&mut req_buf);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello",
            );
            let _ = stream.flush();
        });

        let client = build_http_client_with_read_timeout(Duration::from_secs(2))
            .expect("build blocking client");
        let body = client
            .get(format!("http://{addr}/test.onnx"))
            .send()
            .expect("send")
            .text()
            .expect("read body");
        assert_eq!(body, "hello");
        server.join().expect("server");
    }
}

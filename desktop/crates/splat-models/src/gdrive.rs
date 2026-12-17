//! Resumable Google Drive / HTTP model downloader with confirmation form parsing and SHA-256 verification.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reqwest::blocking::{Client, Response};
use reqwest::header::{CONTENT_TYPE, RANGE};
use reqwest::{StatusCode, Url};
use sha2::{Digest, Sha256};

use crate::manifest::ModelEntry;
use crate::{DownloadProgress, ModelError};

pub(crate) const DEFAULT_GDRIVE_BASE_URL: &str = "https://drive.google.com";
const IO_CHUNK_BYTES: usize = 64 * 1024;

/// Returns `<model_path>.part` while preserving the full model filename.
pub(crate) fn part_path_for(model_path: &Path) -> PathBuf {
    let mut os = OsString::from(model_path.as_os_str());
    os.push(".part");
    PathBuf::from(os)
}

/// Formats the Google Drive download URL for `file_id`.
pub(crate) fn build_gdrive_url(base_url: &str, file_id: &str) -> String {
    format!(
        "{}/uc?export=download&id={}",
        base_url.trim_end_matches('/'),
        file_id
    )
}

/// Builds a blocking `reqwest` client with rustls-tls, cookie jar, and per-operation read/connect timeouts.
///
/// Note: in `reqwest::blocking::ClientBuilder`, `.timeout(d)` applies per blocking operation (`send()` and each
/// `Response::read()` chunk) without imposing a total-transfer cap on multi-gigabyte streaming downloads, whereas
/// `reqwest::ClientBuilder::read_timeout` requires a Tokio reactor during `blocking::Response::read`.
pub(crate) fn build_http_client() -> Result<Client, ModelError> {
    build_http_client_with_read_timeout(Duration::from_secs(30))
}

fn build_http_client_with_read_timeout(read_timeout: Duration) -> Result<Client, ModelError> {
    Ok(Client::builder()
        .cookie_store(true)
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

/// Downloads a model from `initial_url` (supporting Google Drive confirmation interstitials and `.part` resume).
pub(crate) fn download_to_path(
    client: &Client,
    initial_url: &str,
    entry: &ModelEntry,
    dest_path: &Path,
    is_gdrive: bool,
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

    let resp = fetch_binary_response(client, initial_url, offset, is_gdrive, cancel)?;

    let resp = if resp.status() == StatusCode::RANGE_NOT_SATISFIABLE && offset > 0 {
        let _ = std::fs::remove_file(&part_path);
        offset = 0;
        fetch_binary_response(client, initial_url, 0, is_gdrive, cancel)?
    } else {
        resp
    };

    if is_html_response(&resp) {
        let snippet = extract_html_snippet(&resp.text().unwrap_or_default());
        return Err(ModelError::DriveQuotaOrHtml(snippet));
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

fn fetch_binary_response(
    client: &Client,
    initial_url: &str,
    offset: u64,
    is_gdrive: bool,
    cancel: &AtomicBool,
) -> Result<Response, ModelError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(ModelError::Cancelled);
    }

    let resp = send_get_with_range(client, initial_url, offset)?;
    if !is_gdrive || !is_html_response(&resp) {
        return Ok(resp);
    }

    if !resp.status().is_success() {
        let html = resp.text().unwrap_or_default();
        return Err(ModelError::DriveQuotaOrHtml(extract_html_snippet(&html)));
    }

    let final_url = resp.url().clone();
    let html = resp.text()?;
    let Some(confirm_url) = parse_download_form(&html, &final_url) else {
        return Err(ModelError::DriveQuotaOrHtml(extract_html_snippet(&html)));
    };

    if cancel.load(Ordering::Relaxed) {
        return Err(ModelError::Cancelled);
    }

    send_get_with_range(client, confirm_url.as_str(), offset)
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

/// Parses Google Drive's `<form id="download-form" action="...">` confirmation page.
pub(crate) fn parse_download_form(html: &str, base_url: &Url) -> Option<Url> {
    let lower = html.to_ascii_lowercase();
    let mut search_pos = 0usize;

    while let Some(rel_start) = lower[search_pos..].find("<form") {
        let form_start = search_pos + rel_start;
        let Some(rel_tag_end) = html[form_start..].find('>') else {
            break;
        };
        let tag_end = form_start + rel_tag_end + 1;
        let open_tag = &html[form_start..tag_end];

        if get_attr(open_tag, "id").as_deref() == Some("download-form") {
            let action = get_attr(open_tag, "action")?;
            let action = unescape_html_entities(&action);
            let form_end = lower[tag_end..]
                .find("</form>")
                .map(|rel| tag_end + rel)
                .unwrap_or(html.len());
            let inner = &html[tag_end..form_end];

            let mut target_url = base_url.join(&action).ok()?;
            let inputs = extract_form_inputs(inner);
            {
                let mut pairs = target_url.query_pairs_mut();
                for (name, value) in inputs {
                    pairs.append_pair(&name, &value);
                }
            }
            return Some(target_url);
        }

        search_pos = tag_end;
    }

    None
}

fn extract_form_inputs(inner_html: &str) -> Vec<(String, String)> {
    let lower = inner_html.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut pos = 0usize;

    while let Some(rel_start) = lower[pos..].find("<input") {
        let start = pos + rel_start;
        let Some(rel_end) = inner_html[start..].find('>') else {
            break;
        };
        let end = start + rel_end + 1;
        let tag = &inner_html[start..end];

        let input_type = get_attr(tag, "type").map(|s| s.to_ascii_lowercase());
        let skip = matches!(
            input_type.as_deref(),
            Some("submit" | "button" | "image" | "reset")
        );
        if !skip {
            if let Some(name) = get_attr(tag, "name") {
                let value = get_attr(tag, "value").unwrap_or_default();
                out.push((
                    unescape_html_entities(&name),
                    unescape_html_entities(&value),
                ));
            }
        }

        pos = end;
    }

    out
}

fn get_attr(tag: &str, attr_name: &str) -> Option<String> {
    let bytes = tag.as_bytes();
    let mut i = 0usize;

    // Skip tag name like `<form` or `<input`.
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }

    while i < bytes.len() {
        while i < bytes.len()
            && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/' || bytes[i] == b'>')
        {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'>'
        {
            i += 1;
        }
        let name = &tag[name_start..i];

        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }

        let value = if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let quote = bytes[i];
                i += 1;
                let val_start = i;
                while i < bytes.len() && bytes[i] != quote {
                    i += 1;
                }
                let val = &tag[val_start..i];
                if i < bytes.len() {
                    i += 1;
                }
                val
            } else {
                let val_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                    i += 1;
                }
                &tag[val_start..i]
            }
        } else {
            ""
        };

        if name.eq_ignore_ascii_case(attr_name) {
            return Some(value.to_string());
        }
    }

    None
}

fn unescape_html_entities(input: &str) -> String {
    input
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_download_form_with_reordered_attributes_and_quotes() {
        let html = r#"
        <html><body>
          <form action='https://drive.usercontent.google.com/download' id='download-form' method='get'>
            <input type="submit" value="Download anyway">
            <input value="abc123" name="id" type="hidden">
            <input type="hidden" name="export" value="download">
            <input type="hidden" name="confirm" value="t">
            <input type="hidden" name="uuid" value="u-42">
          </form>
        </body></html>
        "#;
        let base = Url::parse("https://drive.google.com/uc?export=download&id=abc123").unwrap();
        let parsed = parse_download_form(html, &base).expect("must parse form");
        assert_eq!(
            parsed.as_str(),
            "https://drive.usercontent.google.com/download?id=abc123&export=download&confirm=t&uuid=u-42"
        );
    }

    #[test]
    fn quota_page_without_download_form_returns_none() {
        let html = "<html><body><p>Download quota exceeded for this file.</p></body></html>";
        let base = Url::parse("https://drive.google.com/uc?export=download&id=abc123").unwrap();
        assert!(parse_download_form(html, &base).is_none());
    }

    #[test]
    fn http_client_builds_with_read_timeout_and_times_out_stalled_socket() {
        assert!(build_http_client().is_ok());

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req_buf = [0u8; 1024];
                let _ = stream.read(&mut req_buf);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 1024\r\nConnection: close\r\n\r\nhello",
                );
                let _ = stream.flush();
                let _ = done_rx.recv_timeout(Duration::from_secs(5));
            }
        });

        let client = build_http_client_with_read_timeout(Duration::from_millis(120)).unwrap();
        let mut resp = client
            .get(format!("http://{addr}/model.onnx"))
            .send()
            .unwrap();
        let mut buf = [0u8; 64];
        let n = resp.read(&mut buf).unwrap();
        assert_eq!(&buf[..n], b"hello");

        let err = resp
            .read(&mut buf)
            .expect_err("stalled socket read must time out");
        let is_reqwest_timeout = err
            .get_ref()
            .and_then(|e| e.downcast_ref::<reqwest::Error>())
            .is_some_and(|re| re.is_timeout());
        assert!(
            err.kind() == std::io::ErrorKind::TimedOut || is_reqwest_timeout,
            "expected timeout error, got {err:?}"
        );
        let _ = done_tx.send(());
        let _ = server.join();

        // Also verify multi-chunk streaming whose total duration exceeds per-read timeout succeeds.
        let listener2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let server2 = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener2.accept() {
                let mut req_buf = [0u8; 1024];
                let _ = stream.read(&mut req_buf);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\nConnection: close\r\n\r\n",
                );
                let _ = stream.flush();
                for chunk in [b"12345", b"67890", b"abcde", b"fghij"] {
                    std::thread::sleep(Duration::from_millis(55));
                    let _ = stream.write_all(chunk);
                    let _ = stream.flush();
                }
            }
        });
        let client2 = build_http_client_with_read_timeout(Duration::from_millis(120)).unwrap();
        let mut resp2 = client2
            .get(format!("http://{addr2}/slow_ok.onnx"))
            .send()
            .unwrap();
        let mut body = Vec::new();
        resp2.read_to_end(&mut body).unwrap();
        assert_eq!(&body, b"1234567890abcdefghij");
        let _ = server2.join();
    }
}

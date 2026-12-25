use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use custom_types::llm_ls::{Backend, Ide, TokenizerConfig};
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::warn;

use crate::backend::build_headers;
use crate::error::{Error, Result};

#[derive(Hash, PartialEq, Eq)]
enum Source {
    Local(PathBuf),
    Hub(String),
    Download(String, PathBuf),
}

#[derive(Default)]
enum State {
    #[default]
    Empty,
    Ready(Arc<Tokenizer>),
    Failed(Instant),
}

#[derive(Default)]
pub(crate) struct TokenizerCache {
    entries: Mutex<HashMap<Source, Arc<Mutex<State>>>>,
}

impl TokenizerCache {
    pub(crate) async fn get(
        &self,
        config: Option<&TokenizerConfig>,
        client: &reqwest::Client,
        cache_dir: &Path,
        ide: Ide,
    ) -> Result<Option<Arc<Tokenizer>>> {
        let Some(config) = config else {
            return Ok(None);
        };
        let source = match config {
            TokenizerConfig::Local { path } => Source::Local(path.clone()),
            TokenizerConfig::HuggingFace { repository, .. } => Source::Hub(repository.clone()),
            TokenizerConfig::Download { url, to } => Source::Download(url.clone(), to.clone()),
        };
        // Share a cold load without blocking requests for other tokenizers.
        let entry = self.entries.lock().await.entry(source).or_default().clone();
        let mut state = entry.lock().await;
        match &*state {
            State::Ready(tokenizer) => return Ok(Some(tokenizer.clone())),
            State::Failed(at) if at.elapsed() < Duration::from_secs(60) => return Ok(None),
            _ => {}
        }
        match load(config, client, cache_dir, ide).await {
            Ok(tokenizer) => {
                let tokenizer = Arc::new(tokenizer);
                *state = State::Ready(tokenizer.clone());
                Ok(Some(tokenizer))
            }
            Err(err) => {
                *state = State::Failed(Instant::now());
                Err(err)
            }
        }
    }
}

async fn read_file(path: PathBuf) -> Result<Tokenizer> {
    tokio::task::spawn_blocking(move || tokenizers::from_file(path))
        .await?
        .map_err(Error::from)
}

async fn load(
    config: &TokenizerConfig,
    client: &reqwest::Client,
    cache_dir: &Path,
    ide: Ide,
) -> Result<Tokenizer> {
    let (path, url, token) = match config {
        TokenizerConfig::Local { path } => return read_file(path.clone()).await,
        TokenizerConfig::HuggingFace {
            repository,
            api_token,
        } => {
            let (org, repo) = repository
                .split_once('/')
                .ok_or(Error::InvalidRepositoryId)?;
            if [org, repo].iter().any(|part| {
                part.is_empty()
                    || matches!(*part, "." | "..")
                    || !part
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            }) {
                return Err(Error::InvalidRepositoryId);
            }
            (
                cache_dir.join(org).join(repo).join("tokenizer.json"),
                format!("https://huggingface.co/{repository}/resolve/main/tokenizer.json"),
                api_token.as_ref(),
            )
        }
        TokenizerConfig::Download { url, to } => (to.clone(), url.clone(), None),
    };
    if path.exists() {
        match read_file(path.clone()).await {
            Ok(tokenizer) => return Ok(tokenizer),
            Err(err) => {
                warn!("cached tokenizer could not be loaded, fetching a replacement: {err}")
            }
        }
    }

    let headers = build_headers(&Backend::default(), token, ide)?;
    let bytes = client
        .get(url)
        .headers(headers)
        .timeout(Duration::from_secs(30))
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;
    tokio::task::spawn_blocking(move || {
        // Only publish a complete, parseable file, even across concurrent server processes.
        let tokenizer = tokenizers::from_bytes(&bytes)?;
        let parent = path.parent().ok_or(Error::InvalidTokenizerPath)?;
        std::fs::create_dir_all(parent)?;
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        file.write_all(&bytes)?;
        file.persist(path).map_err(|err| err.error)?;
        Ok(tokenizer)
    })
    .await?
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    const BPE: &str = r#"{
        "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
        "normalizer":null, "pre_tokenizer":null, "post_processor":null, "decoder":null,
        "model":{"type":"BPE", "vocab":{"a":0,"b":1,"ab":2}, "merges":[["a","b"]]}
    }"#;

    async fn serve_once(body: &'static str, to: PathBuf) -> TokenizerConfig {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/tokenizer.json", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            socket.read(&mut request).await.unwrap();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        TokenizerConfig::Download { url, to }
    }

    #[tokio::test]
    async fn concurrent_requests_repair_corrupt_cache_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, "").unwrap();
        let config = serve_once(BPE, path.clone()).await;
        let client = reqwest::Client::new();
        let cache = TokenizerCache::default();
        let get = || cache.get(Some(&config), &client, dir.path(), Ide::Neovim);
        let (first, second) = tokio::join!(get(), get());
        assert!(Arc::ptr_eq(
            &first.unwrap().unwrap(),
            &second.unwrap().unwrap()
        ));
        assert_eq!(std::fs::read_to_string(path).unwrap(), BPE);
        assert!(cache
            .get(None, &client, dir.path(), Ide::Neovim)
            .await
            .unwrap()
            .is_none());
        // A new server can load the file after the HTTP listener is gone.
        load(&config, &client, dir.path(), Ide::Neovim)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn failed_download_does_not_publish_or_repeat() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        let config = serve_once("invalid", path.clone()).await;
        let client = reqwest::Client::new();
        let cache = TokenizerCache::default();
        let get = || cache.get(Some(&config), &client, dir.path(), Ide::Neovim);
        assert!(matches!(get().await, Err(Error::Tokenizer(_))));
        assert!(!path.exists());
        assert!(get().await.unwrap().is_none());
    }

    #[test]
    fn merged_pairs_fit_on_both_sides_of_cursor() {
        let tokenizer = tokenizers::from_str(BPE).unwrap();
        let text = ropey::Rope::from_str("abab");
        let fim = custom_types::llm_ls::FimParams {
            enabled: true,
            prefix: "<fim_prefix>".into(),
            middle: "<fim_middle>".into(),
            suffix: "<fim_suffix>".into(),
        };
        let prompt = |window| {
            crate::build_prompt(
                tower_lsp::lsp_types::Position::new(0, 2),
                &text,
                &fim,
                Some(&tokenizer),
                window,
            )
        };
        assert_eq!(
            prompt(5).unwrap(),
            "<fim_prefix>ab<fim_suffix>ab<fim_middle>"
        );
        assert!(matches!(prompt(2), Err(Error::InvalidContextWindow)));
    }
}

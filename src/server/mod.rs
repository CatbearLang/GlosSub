//! Local Axum HTTP + SSE server, RFC 9110 Range media streaming, same-origin guard,
//! background job orchestrator, and `rust-embed` SPA delivery.

pub mod jobs;
pub mod routes;

use crate::error::GlossubError;
use crate::{compiled_gpu_backend, config::AppConfig, db::Database, error::Result};
use jobs::AppState;
use routes::build_router;
use sha2::{Digest, Sha256};
use std::{
    io::{IsTerminal, Write},
    time::Duration,
};

#[derive(serde::Serialize, serde::Deserialize)]
struct Instance {
    executable: String,
    instance_id: String,
    port: u16,
    host: String,
}

fn executable_id() -> Result<String> {
    let path = std::env::current_exe()?.canonicalize()?;
    Ok(hex::encode(Sha256::digest(format!(
        "{}:{}",
        env!("CARGO_PKG_VERSION"),
        path.display()
    ))))
}

async fn running_instance(dir: &std::path::Path) -> Option<String> {
    let bytes = std::fs::read(dir.join("server.json")).ok()?;
    let info: Instance = serde_json::from_slice(&bytes).ok()?;
    if info.executable != executable_id().ok()?
        || !matches!(info.host.as_str(), "localhost" | "127.0.0.1")
    {
        return None;
    }
    let url = format!("http://127.0.0.1:{}", info.port);
    let health = local_status(info.port, "health").await?;
    (health["instance_id"].as_str() == Some(info.instance_id.as_str())
        && health["version"] == env!("CARGO_PKG_VERSION"))
    .then_some(url)
}

async fn local_status(port: u16, route: &str) -> Option<serde_json::Value> {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(2))
        .build()
        .ok()?
        .get(format!("http://127.0.0.1:{port}/api/{route}"))
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()
}

// Older copies did not take server.lock. Never run recovery over their active database.
async fn legacy_profile(port: u16) -> Option<std::path::PathBuf> {
    let health = local_status(port, "health").await?;
    if health["ok"] != true
        || !health["instance_id"].is_null()
        || !health["gpu_accel"].is_string()
        || !health["version"].is_string()
    {
        return None;
    }
    let config = local_status(port, "config").await?;
    if config["version"] != health["version"] || !config["whisper"].is_object() {
        return None;
    }
    Some(config["data_dir"].as_str()?.into())
}

async fn bind_workbench(host: &str, port: u16, open: bool) -> Result<TcpListener> {
    match TcpListener::bind((host, port)).await {
        Ok(listener) => Ok(listener),
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && port != 0 => {
            let listener = TcpListener::bind((host, 0)).await?;
            let free = listener.local_addr()?.port();
            let message = format!(
                "Port {port} is occupied by another instance or program. Free port: {free}. The existing service will not be opened."
            );
            if !open {
                return Err(GlossubError::Config(format!(
                    "{message} Run glossub serve --port {free} or --port 0 to choose a free port."
                )));
            }
            eprintln!("{message}");
            if std::io::stdin().is_terminal() {
                eprint!("Start this copy on port {free}? [Y/n] ");
                std::io::stderr().flush()?;
                let mut answer = String::new();
                std::io::stdin().read_line(&mut answer)?;
                if !matches!(
                    answer.trim().to_lowercase().as_str(),
                    "" | "y" | "yes" | "s" | "si" | "sí"
                ) {
                    return Err(GlossubError::Cancelled);
                }
            }
            Ok(listener)
        }
        Err(e) => Err(e.into()),
    }
}
use tokio::net::TcpListener;

/// Starts the local GlosSub web server and blocks until Ctrl+C / SIGTERM shutdown.
pub async fn serve(
    config: AppConfig,
    host_override: Option<String>,
    port_override: Option<u16>,
    open_browser: bool,
) -> Result<()> {
    let host = host_override.unwrap_or_else(|| config.server.host.clone());
    let port = port_override.unwrap_or(config.server.port);
    let data_dir = config.resolve_data_dir();

    // A failed second launch must never recover the first server's running jobs.
    std::fs::create_dir_all(&data_dir)?;
    let lock = std::fs::File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(data_dir.join("server.lock"))?;
    if lock.try_lock().is_err() {
        if open_browser && let Some(url) = running_instance(&data_dir).await {
            println!("Opening this copy's existing workbench at {url}");
            open::that_detached(&url)?;
            return Ok(());
        }
        return Err(GlossubError::Config(format!(
            "The data directory {} is in use. Close that instance or set GLOSSUB_HOME to a separate directory and use --port 0.",
            data_dir.display()
        )));
    }
    let listener = bind_workbench(&host, port, open_browser).await?;
    let local_addr = listener.local_addr()?;
    if port != 0
        && port != local_addr.port()
        && matches!(host.as_str(), "127.0.0.1" | "localhost")
        && let Some(profile) = legacy_profile(port).await
        && (profile == data_dir
            || profile
                .to_string_lossy()
                .eq_ignore_ascii_case(&data_dir.to_string_lossy()))
    {
        return Err(GlossubError::Config(format!(
            "An earlier GlosSub on port {port} uses these data. Close it or set GLOSSUB_HOME to a separate folder before reopening."
        )));
    }
    config.ensure_dirs()?;
    let db = Database::open(config.db_path())?;
    let state = AppState::new(config, db).await?;
    let router = build_router(state.clone());
    let record = Instance {
        executable: executable_id()?,
        instance_id: state.instance_id.clone(),
        host: host.clone(),
        port: local_addr.port(),
    };
    std::fs::write(data_dir.join("server.json"), serde_json::to_vec(&record)?)?;

    let display_host = match host.as_str() {
        "0.0.0.0" | "::" => "127.0.0.1",
        other => other,
    };
    let url = format!("http://{display_host}:{}", local_addr.port());

    let is_loopback = matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]");

    println!();
    println!(
        "  GlosSub v{}  ({} accel)",
        env!("CARGO_PKG_VERSION"),
        compiled_gpu_backend()
    );
    println!("  Local workbench:  {url}");
    println!("  Data directory:   {}", data_dir.display());
    if !is_loopback {
        println!(
            "  WARNING: Bound to non-loopback interface '{host}'. GlosSub has no authentication; expose only on trusted networks."
        );
    }
    println!("  Press Ctrl+C to stop.");
    println!();

    if open_browser && let Err(err) = open::that_detached(&url) {
        tracing::warn!(%url, error = %err, "could not open system browser automatically");
    }

    let shutdown_state = state.clone();
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            tracing::info!("shutdown signal received; cancelling active jobs");
            shutdown_state.cancel_all_active().await;
        })
        .await?;

    let _ = std::fs::remove_file(data_dir.join("server.json"));
    drop(lock);
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn reopen_requires_the_same_copy_and_instance_even_after_port_reuse() {
        use axum::{Json, Router, routing::get};
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route("/api/health",get(|| async {
            Json(serde_json::json!({"instance_id":"running","version":env!("CARGO_PKG_VERSION")}))
        }));
        let worker = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        for (executable, instance_id, expected) in [
            (executable_id().unwrap(), "running", true),
            (executable_id().unwrap(), "old", false),
            ("another copy".into(), "running", false),
        ] {
            let record = Instance {
                executable,
                instance_id: instance_id.into(),
                port,
                host: "127.0.0.1".into(),
            };
            std::fs::write(
                dir.path().join("server.json"),
                serde_json::to_vec(&record).unwrap(),
            )
            .unwrap();
            assert_eq!(running_instance(dir.path()).await.is_some(), expected);
        }
        worker.abort();
    }

    #[tokio::test]
    async fn occupied_port_is_reported_and_an_alternative_is_reserved() {
        let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = occupied.local_addr().unwrap().port();
        let error = bind_workbench("127.0.0.1", port, false).await.unwrap_err();
        assert!(error.to_string().contains("Free port"));
        let other = bind_workbench("127.0.0.1", 0, false).await.unwrap();
        assert_ne!(other.local_addr().unwrap().port(), port);
    }
}

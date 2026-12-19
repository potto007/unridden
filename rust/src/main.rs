use clap::Parser;
use std::{path::PathBuf, sync::Arc, time::Duration};
use unridden::{Engine, NativeConfig};

#[derive(Parser)]
#[command(name = "unridden-server", version)]
struct Args {
    #[arg(long, requires = "no_v1")]
    gateway: bool,
    #[arg(long)]
    snapshots: bool,
    #[arg(long, requires = "snapshots")]
    no_v1: bool,
    #[arg(long)]
    snapshot_worker: Option<PathBuf>,
    #[arg(long, default_value = "build/api-snapshot-worker/build.json")]
    snapshot_manifest: PathBuf,
    #[arg(long, default_value = "build/snapshots")]
    snapshot_store_dir: PathBuf,
    #[arg(long, default_value_t = 2147483648)]
    snapshot_host_bytes: u64,
    #[arg(long, default_value_t = 3600)]
    snapshot_ttl: u64,
    #[arg(long, default_value = "split18-30-v1")]
    snapshot_profile: String,
    #[arg(long)]
    snapshot_reference: bool,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8090)]
    port: u16,
    #[cfg(unix)]
    #[arg(long)]
    uds: Option<PathBuf>,
    #[arg(long, default_value = "build/api-worker/build.json")]
    manifest: PathBuf,
    #[arg(long)]
    worker: Option<PathBuf>,
    #[arg(long, default_value = "models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")]
    model_path: PathBuf,
    #[arg(long)]
    model_sha256: Option<String>,
    #[arg(long)]
    shard: Option<PathBuf>,
    #[arg(long)]
    gpu: bool,
    #[arg(long, default_value_t = 2048)]
    context: usize,
    #[arg(long, default_value_t = 256)]
    batch: usize,
    #[arg(long, default_value_t = 256)]
    ubatch: usize,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    #[arg(long)]
    batched: bool,
    #[arg(long, default_value_t = 8192)]
    batched_context: usize,
    #[arg(long, default_value_t = 120.0)]
    request_timeout: f64,
    #[arg(long, default_value_t = 600.0)]
    startup_timeout: f64,
    #[arg(long, conflicts_with = "no_v1")]
    calibration_table: Option<PathBuf>,
    #[arg(long, requires = "calibration_table")]
    gate_config: Option<PathBuf>,
}

async fn shutdown() {
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        tokio::select! {_=term.recv()=>(),_=tokio::signal::ctrl_c()=>()}
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Args::parse();
    let c = NativeConfig {
        manifest: a.manifest,
        worker: a.worker,
        model: a.model_path,
        model_sha256: a.model_sha256,
        shard: a.shard,
        gpu: a.gpu,
        context_size: a.context,
        batch_size: a.batch,
        ubatch_size: a.ubatch,
        threads: a.threads,
        batched: a.batched,
        batched_context: a.batched_context,
        request_timeout: Duration::try_from_secs_f64(a.request_timeout)?,
        startup_timeout: Duration::try_from_secs_f64(a.startup_timeout)?,
        calibration_table: a.calibration_table,
        gate_config: a.gate_config,
        ..NativeConfig::default()
    };
    let engine = if a.no_v1 {
        None
    } else {
        Some(Arc::new(Engine::start(c.clone()).await?))
    };
    let snapshots = if a.snapshots {
        let native = NativeConfig {
            manifest: a.snapshot_manifest,
            worker: a.snapshot_worker,
            shard: None,
            calibration_table: None,
            gate_config: None,
            batched: false,
            ..c
        };
        let cfg = unridden::snapshots::SnapshotConfig {
            native,
            store: a.snapshot_store_dir,
            host_bytes: a.snapshot_host_bytes,
            default_ttl: a.snapshot_ttl,
            profile: a.snapshot_profile,
            reference: a.snapshot_reference,
        };
        Some(Arc::new(unridden::snapshots::Snapshots::start(cfg).await?))
    } else {
        None
    };
    let app = match &snapshots {
        Some(s) if a.gateway => unridden::gateway_router(s.clone()),
        Some(s) => unridden::snapshot_router(engine.clone(), s.clone()),
        None => unridden::router(engine.clone().ok_or("no enabled backend")?),
    };
    let close = async {
        if let Some(e) = engine {
            e.close().await
        }
        if let Some(s) = snapshots {
            s.close().await
        }
    };
    #[cfg(unix)]
    if let Some(path) = a.uds {
        let socket = tokio::net::UnixListener::bind(&path)?;
        axum::serve(socket, app)
            .with_graceful_shutdown(shutdown())
            .await?;
        close.await;
        return Ok(());
    }
    let socket = tokio::net::TcpListener::bind((a.host, a.port)).await?;
    axum::serve(socket, app)
        .with_graceful_shutdown(shutdown())
        .await?;
    close.await;
    Ok(())
}

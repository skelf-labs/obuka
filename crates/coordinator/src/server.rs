//! Coordinator server implementation.

use anyhow::Result;
use axum::{
    extract::State,
    http::{header, Request, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{error, info, warn};

use gpu_aware_common::Config;

use crate::messaging::MessagingServer;
use crate::raft::StateStore;
use crate::state::CoordinatorState;

/// Shared application state.
pub struct AppState {
    pub config: Config,
    pub coordinator: Arc<RwLock<CoordinatorState>>,
    #[allow(dead_code)]
    pub store: Arc<StateStore>,
}

/// Run the coordinator server.
pub async fn run(
    config: Config,
    admin_addr: String,
    nng_addr: String,
    _peers: Vec<String>,
) -> Result<()> {
    // Initialize sled database
    let data_dir = &config.storage.data_dir;
    let db_path = format!("{}/coordinator.db", data_dir);

    info!(path = %db_path, "Opening state store database");
    let db = StateStore::open_db(&db_path).map_err(|e| anyhow::anyhow!("Failed to open database: {}", e))?;

    // Create state store (node_id as u64 for Raft compatibility)
    // Use a hash of the node_id string to generate a unique u64
    // This prevents collisions when node_ids are non-numeric
    let node_id_u64: u64 = {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        config.node_id.hash(&mut hasher);
        let hash = hasher.finish();
        // Ensure non-zero (Raft node IDs should be > 0)
        if hash == 0 { 1 } else { hash }
    };
    info!(node_id = %config.node_id, raft_id = node_id_u64, "Generated Raft node ID from string");
    let store = StateStore::new(node_id_u64, db);

    // Create coordinator state with persistent store
    let coordinator = Arc::new(RwLock::new(CoordinatorState::with_store(
        config.node_id.clone(),
        store.clone(),
    )));

    // Load persisted state
    {
        let mut coord = coordinator.write().await;
        if let Err(e) = coord.load_from_store().await {
            warn!(error = %e, "Failed to load state from store");
        }
    }

    let state = Arc::new(AppState {
        config: config.clone(),
        coordinator: coordinator.clone(),
        store: store.clone(),
    });

    // Start NNG messaging server
    // Calculate pubsub port by incrementing the nng port
    let pubsub_addr = {
        // Parse the NNG address to extract and increment port
        if let Some(last_colon) = nng_addr.rfind(':') {
            let (prefix, port_str) = nng_addr.split_at(last_colon + 1);
            if let Ok(port) = port_str.parse::<u16>() {
                format!("{}{}", prefix, port + 1)
            } else {
                // Fallback: just append 1
                format!("{}_pubsub", nng_addr)
            }
        } else {
            format!("{}_pubsub", nng_addr)
        }
    };
    info!(reqrep = %nng_addr, pubsub = %pubsub_addr, "Starting NNG messaging server");

    let messaging = match MessagingServer::new(&nng_addr, &pubsub_addr, store, coordinator, config.node_id.clone(), config.coordinator.api_key.clone()) {
        Ok(server) => server,
        Err(e) => {
            error!(error = %e, "Failed to create messaging server");
            return Err(anyhow::anyhow!("Failed to create messaging server: {}", e));
        }
    };

    if let Err(e) = messaging.start().await {
        error!(error = %e, "Failed to start messaging server");
        return Err(anyhow::anyhow!("Failed to start messaging server: {}", e));
    }

    // Build HTTP router
    // Protected routes (require API key if configured)
    let protected_routes = Router::new()
        .route("/api/v1/topology", post(submit_topology))
        .route("/api/v1/agents", get(list_agents))
        .route("/api/v1/plans", get(get_plans))
        .route("/api/v1/plans/tac", get(get_tac_plan))
        .route("/api/v1/plans/ago", get(get_ago_plan))
        .route("/api/v1/plans/fp8", get(get_fp8_plan))
        .route("/api/v1/replan", post(trigger_replan))
        .layer(middleware::from_fn_with_state(state.clone(), auth_middleware));

    // Public routes (no authentication)
    let public_routes = Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/status", get(status))
        .route("/metrics", get(metrics))
        .route("/dashboard", get(dashboard_redirect))
        .route("/dashboard/", get(dashboard_index))
        .route("/dashboard/*path", get(dashboard_assets));

    let app = public_routes
        .merge(protected_routes)
        .with_state(state);

    info!(addr = %admin_addr, "Starting HTTP server");

    let listener = tokio::net::TcpListener::bind(&admin_addr).await?;
    axum::serve(listener, app).await?;

    // Shutdown messaging server on exit
    messaging.shutdown();

    Ok(())
}

/// Join an existing cluster.
pub async fn join_cluster(_config: Config, peer: &str) -> Result<()> {
    info!(peer = %peer, "Joining cluster (not yet implemented)");
    warn!("Cluster join is not yet implemented");
    Ok(())
}

/// Get cluster status from a coordinator.
pub async fn get_status(addr: &str) -> Result<ClusterStatus> {
    let url = format!("{}/status", addr);
    let resp = reqwest::get(&url).await?;
    let status: ClusterStatus = resp.json().await?;
    Ok(status)
}

// === Authentication Middleware ===

/// Authentication middleware that checks the X-API-Key header.
/// If no API key is configured, all requests are allowed.
async fn auth_middleware(
    State(state): State<Arc<AppState>>,
    request: Request<axum::body::Body>,
    next: Next,
) -> Response {
    // If no API key is configured, allow all requests
    let api_key = match &state.config.coordinator.api_key {
        Some(key) if !key.is_empty() => key,
        _ => return next.run(request).await,
    };

    // Check the X-API-Key header
    let provided_key = request
        .headers()
        .get("X-API-Key")
        .and_then(|v| v.to_str().ok());

    match provided_key {
        Some(key) if key == api_key => next.run(request).await,
        _ => {
            warn!("Unauthorized API request");
            (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({
                    "error": "Unauthorized",
                    "message": "Invalid or missing API key"
                })),
            )
                .into_response()
        }
    }
}

// === HTTP Handlers ===

/// Liveness probe.
async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, "ok")
}

/// Readiness probe.
async fn readyz(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let coordinator = state.coordinator.read().await;
    if coordinator.is_ready() {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready")
    }
}

/// Get cluster status.
async fn status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let coordinator = state.coordinator.read().await;
    let status = ClusterStatus {
        node_id: state.config.node_id.clone(),
        state: coordinator.state_name().to_string(),
        is_leader: coordinator.is_leader(),
        leader_id: coordinator.leader_id().map(|s| s.to_string()),
        connected_agents: coordinator.agent_count(),
        plan_versions: coordinator.plan_versions(),
    };
    Json(status)
}

/// Prometheus metrics endpoint.
async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let coordinator = state.coordinator.read().await;
    let versions = coordinator.plan_versions();
    let agent_count = coordinator.agent_count();
    let is_leader = if coordinator.is_leader() { 1 } else { 0 };
    let is_ready = if coordinator.is_ready() { 1 } else { 0 };

    let metrics = format!(
        r#"# HELP gpu_aware_coordinator_up Coordinator is up
# TYPE gpu_aware_coordinator_up gauge
gpu_aware_coordinator_up 1

# HELP gpu_aware_coordinator_is_leader Whether this node is the Raft leader
# TYPE gpu_aware_coordinator_is_leader gauge
gpu_aware_coordinator_is_leader {is_leader}

# HELP gpu_aware_coordinator_is_ready Whether this node is ready to serve
# TYPE gpu_aware_coordinator_is_ready gauge
gpu_aware_coordinator_is_ready {is_ready}

# HELP gpu_aware_connected_agents Number of connected agents
# TYPE gpu_aware_connected_agents gauge
gpu_aware_connected_agents {agent_count}

# HELP gpu_aware_tac_plan_version Current TAC plan version
# TYPE gpu_aware_tac_plan_version gauge
gpu_aware_tac_plan_version {tac_version}

# HELP gpu_aware_ago_plan_version Current AGO plan version
# TYPE gpu_aware_ago_plan_version gauge
gpu_aware_ago_plan_version {ago_version}

# HELP gpu_aware_fp8_plan_version Current FP8 plan version
# TYPE gpu_aware_fp8_plan_version gauge
gpu_aware_fp8_plan_version {fp8_version}
"#,
        is_leader = is_leader,
        is_ready = is_ready,
        agent_count = agent_count,
        tac_version = versions.tac,
        ago_version = versions.ago,
        fp8_version = versions.fp8,
    );
    (
        StatusCode::OK,
        [("Content-Type", "text/plain; version=0.0.4")],
        metrics,
    )
}

/// Redirect /dashboard to /dashboard/
async fn dashboard_redirect() -> impl IntoResponse {
    axum::response::Redirect::permanent("/dashboard/")
}

/// Serve dashboard index.
async fn dashboard_index(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    use crate::dashboard::DashboardAssets;

    // Try to serve the built Vue.js dashboard
    if let Some(content) = DashboardAssets::get("index.html") {
        return (
            StatusCode::OK,
            [("Content-Type", "text/html; charset=utf-8")],
            content.data.to_vec(),
        );
    }

    // Fallback to inline dashboard if Vue.js build not available
    let coordinator = state.coordinator.read().await;
    let versions = coordinator.plan_versions();
    let agent_count = coordinator.agent_count();
    let is_leader = coordinator.is_leader();

    let html = crate::dashboard::fallback_dashboard_html(
        &state.config.node_id,
        is_leader,
        agent_count,
        versions.tac,
        versions.ago,
        versions.fp8,
    );

    (
        StatusCode::OK,
        [("Content-Type", "text/html; charset=utf-8")],
        html.into_bytes(),
    )
}

/// Serve dashboard assets.
async fn dashboard_assets(
    axum::extract::Path(path): axum::extract::Path<String>,
) -> impl IntoResponse {
    use crate::dashboard::DashboardAssets;

    match DashboardAssets::get(&path) {
        Some(content) => {
            let mime = mime_guess::from_path(&path)
                .first_or_octet_stream()
                .to_string();
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, mime),
                    (header::CACHE_CONTROL, "public, max-age=3600".to_string()),
                ],
                content.data.to_vec(),
            )
        }
        None => {
            // For SPA routing, serve index.html for unknown paths without extensions
            if !path.contains('.') {
                if let Some(content) = DashboardAssets::get("index.html") {
                    return (
                        StatusCode::OK,
                        [
                            (header::CONTENT_TYPE, "text/html; charset=utf-8".to_string()),
                            (header::CACHE_CONTROL, "no-cache".to_string()),
                        ],
                        content.data.to_vec(),
                    );
                }
            }
            (
                StatusCode::NOT_FOUND,
                [
                    (header::CONTENT_TYPE, "text/plain".to_string()),
                    (header::CACHE_CONTROL, "no-cache".to_string()),
                ],
                b"Not Found".to_vec(),
            )
        }
    }
}

/// List connected agents.
async fn list_agents(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let coordinator = state.coordinator.read().await;
    let agents = coordinator.list_agents();
    Json(agents)
}

/// Submit topology snapshot.
async fn submit_topology(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TopologySubmission>,
) -> impl IntoResponse {
    let mut coordinator = state.coordinator.write().await;

    match coordinator.submit_topology(payload.node_id, payload.topology) {
        Ok(version) => {
            let response = TopologyResponse {
                accepted: true,
                version,
                replan_triggered: true,
            };
            (StatusCode::OK, Json(response))
        }
        Err(e) => {
            warn!(error = %e, "Failed to submit topology");
            let response = TopologyResponse {
                accepted: false,
                version: 0,
                replan_triggered: false,
            };
            (StatusCode::BAD_REQUEST, Json(response))
        }
    }
}

/// Get all active plans.
async fn get_plans(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let coordinator = state.coordinator.read().await;
    let plans = coordinator.get_plan_summaries();
    Json(plans)
}

/// Get TAC plan.
async fn get_tac_plan(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let coordinator = state.coordinator.read().await;
    match coordinator.get_tac_plan() {
        Some(plan) => (StatusCode::OK, Json(Some(plan.clone()))),
        None => (StatusCode::NOT_FOUND, Json(None)),
    }
}

/// Get AGO plan.
async fn get_ago_plan(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let coordinator = state.coordinator.read().await;
    match coordinator.get_ago_plan() {
        Some(plan) => (StatusCode::OK, Json(Some(plan.clone()))),
        None => (StatusCode::NOT_FOUND, Json(None)),
    }
}

/// Get FP8 plan.
async fn get_fp8_plan(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let coordinator = state.coordinator.read().await;
    match coordinator.get_fp8_plan() {
        Some(plan) => (StatusCode::OK, Json(Some(plan.clone()))),
        None => (StatusCode::NOT_FOUND, Json(None)),
    }
}

/// Trigger manual replan.
async fn trigger_replan(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut coordinator = state.coordinator.write().await;
    match coordinator.trigger_replan() {
        Ok(_) => (StatusCode::OK, Json(ReplanResponse { triggered: true })),
        Err(e) => {
            warn!(error = %e, "Failed to trigger replan");
            (StatusCode::INTERNAL_SERVER_ERROR, Json(ReplanResponse { triggered: false }))
        }
    }
}

// === API Types ===

#[derive(Debug, Serialize, Deserialize)]
pub struct ClusterStatus {
    pub node_id: String,
    pub state: String,
    pub is_leader: bool,
    pub leader_id: Option<String>,
    pub connected_agents: usize,
    pub plan_versions: PlanVersions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanVersions {
    pub tac: u64,
    pub ago: u64,
    pub fp8: u64,
}

#[derive(Debug, Deserialize)]
pub struct TopologySubmission {
    pub node_id: String,
    pub topology: gpu_aware_common::types::TopologySnapshot,
}

#[derive(Debug, Serialize)]
pub struct TopologyResponse {
    pub accepted: bool,
    pub version: u64,
    pub replan_triggered: bool,
}

#[derive(Debug, Serialize)]
pub struct ReplanResponse {
    pub triggered: bool,
}

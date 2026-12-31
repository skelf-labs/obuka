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
use axum_server::tls_rustls::RustlsConfig;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, RwLock};
use tracing::{error, info, warn};

use gpu_aware_common::Config;
use openraft::Raft;

use crate::messaging::MessagingServer;
use crate::raft::{create_raft, raft_routes, RaftRpcState, StateStore, TypeConfig};
use crate::state::{CoordinatorState, PlanSummary};

/// Rate limiter for authentication attempts.
pub struct AuthRateLimiter {
    /// Map of IP address to list of attempt timestamps.
    attempts: Mutex<HashMap<String, Vec<Instant>>>,
    /// Maximum attempts allowed within the window.
    max_attempts: usize,
    /// Time window for rate limiting.
    window: Duration,
    /// Lockout duration after exceeding max attempts.
    lockout: Duration,
}

impl AuthRateLimiter {
    /// Create a new rate limiter.
    pub fn new(max_attempts: usize, window_secs: u64, lockout_secs: u64) -> Self {
        Self {
            attempts: Mutex::new(HashMap::new()),
            max_attempts,
            window: Duration::from_secs(window_secs),
            lockout: Duration::from_secs(lockout_secs),
        }
    }

    /// Check if an IP is rate limited.
    pub async fn is_rate_limited(&self, ip: &str) -> bool {
        let mut attempts = self.attempts.lock().await;
        let now = Instant::now();

        let entry = attempts.entry(ip.to_string()).or_insert_with(Vec::new);

        // Remove old attempts outside the lockout window
        entry.retain(|t| now.duration_since(*t) < self.lockout);

        // Check if locked out (exceeded max attempts)
        if entry.len() >= self.max_attempts {
            // Check if any attempt is within the lockout window
            if let Some(first) = entry.first() {
                if now.duration_since(*first) < self.lockout {
                    return true;
                }
            }
            // Lockout expired, clear attempts
            entry.clear();
        }

        false
    }

    /// Record a failed authentication attempt.
    pub async fn record_failure(&self, ip: &str) {
        let mut attempts = self.attempts.lock().await;
        let now = Instant::now();

        let entry = attempts.entry(ip.to_string()).or_insert_with(Vec::new);

        // Remove attempts outside the time window
        entry.retain(|t| now.duration_since(*t) < self.window);

        // Record this attempt
        entry.push(now);

        if entry.len() >= self.max_attempts {
            warn!(
                ip = %ip,
                attempts = entry.len(),
                lockout_secs = self.lockout.as_secs(),
                "IP rate limited due to too many failed auth attempts"
            );
        }
    }

    /// Clear attempts for an IP (on successful auth).
    pub async fn clear(&self, ip: &str) {
        let mut attempts = self.attempts.lock().await;
        attempts.remove(ip);
    }
}

impl Default for AuthRateLimiter {
    fn default() -> Self {
        // 5 attempts per 60 seconds, 5 minute lockout
        Self::new(5, 60, 300)
    }
}

/// Shared application state.
pub struct AppState {
    pub config: Config,
    pub coordinator: Arc<RwLock<CoordinatorState>>,
    #[allow(dead_code)]
    pub store: Arc<StateStore>,
    /// The Raft consensus instance.
    pub raft: Raft<TypeConfig>,
    /// Rate limiter for authentication.
    pub rate_limiter: AuthRateLimiter,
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
    let db = StateStore::open_db(&db_path)
        .map_err(|e| anyhow::anyhow!("Failed to open database: {}", e))?;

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
        if hash == 0 {
            1
        } else {
            hash
        }
    };
    info!(node_id = %config.node_id, raft_id = node_id_u64, "Generated Raft node ID from string");
    let store = StateStore::new(node_id_u64, db.clone());

    // Create Raft consensus instance
    // Bootstrap if no peers (single-node cluster)
    let bootstrap = _peers.is_empty();
    // Use HTTP address for Raft peer communication
    let self_http_addr = format!("http://{}", admin_addr);
    let raft = match create_raft(node_id_u64, db, bootstrap, self_http_addr).await {
        Ok(r) => r,
        Err(e) => {
            error!(error = %e, "Failed to create Raft instance");
            return Err(e);
        }
    };
    info!(
        node_id = node_id_u64,
        bootstrap = bootstrap,
        "Raft consensus initialized"
    );

    // Create coordinator state with persistent store
    let coordinator = Arc::new(RwLock::new(CoordinatorState::with_store(
        config.node_id.clone(),
        store.clone(),
    )));
    coordinator
        .write()
        .await
        .set_joint_enabled(config.coordinator.joint_planning);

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
        raft: raft.clone(),
        rate_limiter: AuthRateLimiter::default(),
    });

    // Create Raft RPC state for the handlers
    let raft_state = Arc::new(RaftRpcState { raft });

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

    let messaging = match MessagingServer::new(
        &nng_addr,
        &pubsub_addr,
        store,
        coordinator,
        config.node_id.clone(),
        config.coordinator.api_key.clone(),
    )
    .await
    {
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
    // Write routes (require leader for HA mode)
    let write_routes = Router::new()
        .route("/api/v1/topology", post(submit_topology))
        .route("/api/v1/replan", post(trigger_replan))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            leader_only_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ));

    // Read routes (any node can serve reads)
    let read_routes = Router::new()
        .route("/api/v1/agents", get(list_agents))
        .route("/api/v1/plans", get(get_plans))
        .route("/api/v1/plans/tac", get(get_tac_plan))
        .route("/api/v1/plans/ago", get(get_ago_plan))
        .route("/api/v1/plans/fp8", get(get_fp8_plan))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ));

    // Combine protected routes
    let protected_routes = write_routes.merge(read_routes);

    // Public routes (no authentication)
    let public_routes = Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/status", get(status))
        .route("/version", get(version))
        .route("/metrics", get(metrics))
        .route("/dashboard", get(dashboard_redirect))
        .route("/dashboard/", get(dashboard_index))
        .route("/dashboard/*path", get(dashboard_assets));

    // Raft RPC routes (internal cluster communication)
    let raft_rpc_routes = raft_routes(raft_state);

    let app = public_routes
        .merge(protected_routes)
        .with_state(state)
        .merge(raft_rpc_routes);

    // Start HTTP server (with or without TLS)
    if config.coordinator.tls.enabled {
        let cert_path = config
            .coordinator
            .tls
            .cert_path
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("TLS enabled but cert_path not set"))?;
        let key_path = config
            .coordinator
            .tls
            .key_path
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("TLS enabled but key_path not set"))?;

        info!(addr = %admin_addr, cert = %cert_path, "Starting HTTPS server with TLS");

        let rustls_config = RustlsConfig::from_pem_file(cert_path, key_path)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to load TLS certificates: {}", e))?;

        let addr: std::net::SocketAddr = admin_addr
            .parse()
            .map_err(|e| anyhow::anyhow!("Invalid address: {}", e))?;

        axum_server::bind_rustls(addr, rustls_config)
            .serve(app.into_make_service())
            .await
            .map_err(|e| anyhow::anyhow!("HTTPS server error: {}", e))?;
    } else {
        info!(addr = %admin_addr, "Starting HTTP server (TLS disabled)");

        let listener = tokio::net::TcpListener::bind(&admin_addr).await?;
        axum::serve(listener, app).await?;
    }

    // Shutdown messaging server on exit
    messaging.shutdown();

    Ok(())
}

/// Join an existing cluster by sending a join request to the leader.
/// This only sends the join request - the caller should still call run() to start the server.
///
/// # Arguments
/// * `config` - Configuration (used for node_id)
/// * `peer` - HTTP address of an existing cluster member
/// * `our_addr` - Our HTTP admin address for Raft peer communication
pub async fn join_cluster(config: Config, peer: &str, our_addr: &str) -> Result<()> {
    info!(peer = %peer, our_addr = %our_addr, "Sending join request to existing cluster");

    // Generate Raft node ID from config node_id
    let node_id_u64: u64 = {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        config.node_id.hash(&mut hasher);
        let hash = hasher.finish();
        if hash == 0 {
            1
        } else {
            hash
        }
    };

    // Use the provided address
    let our_http_addr = format!("http://{}", our_addr);

    // Send join request to the peer
    let join_url = format!("{}/raft/join", peer);
    let join_request = serde_json::json!({
        "node_id": node_id_u64,
        "addr": our_http_addr
    });

    info!(
        peer = %peer,
        node_id = node_id_u64,
        our_addr = %our_http_addr,
        "Sending join request"
    );

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()?;

    let resp = client
        .post(&join_url)
        .json(&join_request)
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("Failed to send join request: {}", e))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow::anyhow!(
            "Join request failed with status {}: {}",
            status,
            body
        ));
    }

    let join_response: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| anyhow::anyhow!("Failed to parse join response: {}", e))?;

    if join_response["success"].as_bool() != Some(true) {
        let error = join_response["error"].as_str().unwrap_or("Unknown error");
        return Err(anyhow::anyhow!("Join failed: {}", error));
    }

    info!(
        node_id = node_id_u64,
        members = ?join_response["members"],
        "Successfully registered with cluster - starting local node"
    );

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

    // Extract client IP from headers or connection info
    let client_ip = request
        .headers()
        .get("X-Forwarded-For")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(',').next())
        .map(|s| s.trim().to_string())
        .or_else(|| {
            request
                .headers()
                .get("X-Real-IP")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "unknown".to_string());

    // Check if rate limited
    if state.rate_limiter.is_rate_limited(&client_ip).await {
        warn!(ip = %client_ip, "Rate limited - too many auth failures");
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(serde_json::json!({
                "error": "Too Many Requests",
                "message": "Too many authentication failures. Please try again later.",
                "retry_after_secs": 300
            })),
        )
            .into_response();
    }

    // Check the X-API-Key header
    let provided_key = request
        .headers()
        .get("X-API-Key")
        .and_then(|v| v.to_str().ok());

    match provided_key {
        Some(key) if key == api_key => {
            // Clear rate limit on successful auth
            state.rate_limiter.clear(&client_ip).await;
            next.run(request).await
        }
        _ => {
            // Record failed attempt
            state.rate_limiter.record_failure(&client_ip).await;
            warn!(ip = %client_ip, "Unauthorized API request");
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

/// Leader-only write middleware.
/// Rejects write requests if this node is not the Raft leader.
async fn leader_only_middleware(
    State(state): State<Arc<AppState>>,
    request: Request<axum::body::Body>,
    next: Next,
) -> Response {
    // Check if leader-only writes are enabled
    if !state.config.coordinator.leader_only_writes {
        return next.run(request).await;
    }

    // Check if this node is the leader
    let metrics = state.raft.metrics().borrow().clone();
    let is_leader = metrics.current_leader == Some(metrics.id);

    if is_leader {
        return next.run(request).await;
    }

    // Not the leader - return redirect or error
    if let Some(leader_id) = metrics.current_leader {
        // Try to find leader address
        let leader_addr = metrics
            .membership_config
            .membership()
            .nodes()
            .find(|(id, _)| **id == leader_id)
            .map(|(_, node)| node.addr.clone());

        if let Some(addr) = leader_addr {
            warn!(
                leader_id = leader_id,
                leader_addr = %addr,
                "Redirecting write to leader"
            );
            return (
                StatusCode::TEMPORARY_REDIRECT,
                [(header::LOCATION, addr.clone())],
                Json(serde_json::json!({
                    "error": "Not Leader",
                    "message": "This node is not the leader. Redirect to leader.",
                    "leader_addr": addr
                })),
            )
                .into_response();
        }
    }

    // No leader elected yet
    warn!("Write rejected - no leader elected");
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(serde_json::json!({
            "error": "No Leader",
            "message": "No leader is currently elected. Please try again later."
        })),
    )
        .into_response()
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

    // Get Raft metrics for accurate cluster state
    let metrics = state.raft.metrics().borrow().clone();
    let is_leader = metrics.current_leader == Some(metrics.id);
    let leader_id = metrics.current_leader.map(|id| format!("node-{}", id));
    let voter_count = metrics.membership_config.membership().voter_ids().count();

    // Determine state based on Raft
    let raft_state = if voter_count <= 1 {
        "standalone".to_string()
    } else if is_leader {
        "leader".to_string()
    } else if metrics.current_leader.is_some() {
        "follower".to_string()
    } else {
        "candidate".to_string()
    };

    let status = ClusterStatus {
        node_id: state.config.node_id.clone(),
        state: raft_state,
        is_leader,
        leader_id,
        connected_agents: coordinator.agent_count(),
        plan_versions: coordinator.plan_versions(),
        joint_planning: coordinator.joint_enabled(),
    };
    Json(status)
}

/// Get version information.
async fn version() -> impl IntoResponse {
    Json(VersionInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        name: "gpu-aware-coordinator".to_string(),
        git_commit: option_env!("GIT_COMMIT").map(|s| s.to_string()),
    })
}

/// Prometheus metrics endpoint.
async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let coordinator = state.coordinator.read().await;
    let versions = coordinator.plan_versions();
    let agent_count = coordinator.agent_count();
    let is_ready = if coordinator.is_ready() { 1 } else { 0 };

    // Get accurate leader status from Raft
    let raft_metrics = state.raft.metrics().borrow().clone();
    let is_leader = if raft_metrics.current_leader == Some(raft_metrics.id) {
        1
    } else {
        0
    };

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
/// Accepts a TopologySnapshot directly (node_id is inside the topology).
async fn submit_topology(
    State(state): State<Arc<AppState>>,
    Json(topology): Json<gpu_aware_common::types::TopologySnapshot>,
) -> impl IntoResponse {
    let mut coordinator = state.coordinator.write().await;
    let node_id = topology.node_id.clone();

    match coordinator.submit_topology(node_id, topology) {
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
    Json(PlansResponse { plans })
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
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ReplanResponse { triggered: false }),
            )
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
    /// Whether cross-aware joint planning is active.
    #[serde(default = "default_joint_planning")]
    pub joint_planning: bool,
}

fn default_joint_planning() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanVersions {
    pub tac: u64,
    pub ago: u64,
    pub fp8: u64,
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

#[derive(Debug, Serialize)]
pub struct VersionInfo {
    pub version: String,
    pub name: String,
    pub git_commit: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct PlansResponse {
    pub plans: Vec<PlanSummary>,
}

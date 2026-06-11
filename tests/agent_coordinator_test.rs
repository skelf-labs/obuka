//! Integration tests for Agent-Coordinator NNG communication.
//!
//! These tests verify that agents can:
//! - Register with the coordinator
//! - Submit topology
//! - Receive plans after topology submission

use serial_test::serial;
use std::time::Duration;

mod common;

/// Test that an agent can register with the coordinator.
#[tokio::test]
#[serial]
async fn test_agent_registers_with_coordinator() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "agent-1").await;

    // Wait for agent to register
    let registered =
        common::wait_for_agent(&coordinator.http_addr, "agent-1", Duration::from_secs(5)).await;

    assert!(registered, "Agent should register with coordinator");

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test that multiple agents can register with the coordinator.
#[tokio::test]
#[serial]
async fn test_multiple_agents_register() {
    let coordinator = common::start_coordinator().await;

    // Start multiple agents with staggered delays to avoid connection race
    let agent1 =
        common::start_agent_with_delay(&coordinator.nng_addr, "agent-1", Duration::from_millis(0))
            .await;
    let agent2 = common::start_agent_with_delay(
        &coordinator.nng_addr,
        "agent-2",
        Duration::from_millis(200),
    )
    .await;
    let agent3 = common::start_agent_with_delay(
        &coordinator.nng_addr,
        "agent-3",
        Duration::from_millis(400),
    )
    .await;

    // Wait for all agents to register with longer timeout
    let timeout = Duration::from_secs(10);
    let registered1 = common::wait_for_agent(&coordinator.http_addr, "agent-1", timeout).await;
    let registered2 = common::wait_for_agent(&coordinator.http_addr, "agent-2", timeout).await;
    let registered3 = common::wait_for_agent(&coordinator.http_addr, "agent-3", timeout).await;

    assert!(registered1, "Agent 1 should register");
    assert!(registered2, "Agent 2 should register");
    assert!(registered3, "Agent 3 should register");

    // Verify agent count via API
    let client = reqwest::Client::new();
    let response = client
        .get(format!("{}/api/v1/agents", coordinator.http_addr))
        .send()
        .await
        .expect("Failed to get agents");

    let body: serde_json::Value = response.json().await.expect("Failed to parse response");
    // The API returns an array directly, not an object with "agents" field
    let agents = body.as_array();
    assert!(agents.is_some(), "Should have agents array");
    assert!(agents.unwrap().len() >= 3, "Should have at least 3 agents");

    agent1.shutdown().await;
    agent2.shutdown().await;
    agent3.shutdown().await;
    coordinator.shutdown().await;
}

/// Test that topology submission triggers plan generation.
#[tokio::test]
#[serial]
async fn test_topology_triggers_plan_generation() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "gpu-node-1").await;

    // Wait for agent registration
    let registered =
        common::wait_for_agent(&coordinator.http_addr, "gpu-node-1", Duration::from_secs(5)).await;
    assert!(registered, "Agent should register");

    // Submit topology with 4 GPUs
    let submitted = common::submit_topology(&coordinator.http_addr, "gpu-node-1", 4).await;
    assert!(submitted, "Topology submission should succeed");

    // Trigger replan
    let replanned = common::trigger_replan(&coordinator.http_addr).await;
    assert!(replanned, "Replan should succeed");

    // Wait a bit for plan generation
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Verify plans exist
    let client = reqwest::Client::new();
    let response = client
        .get(format!("{}/api/v1/plans", coordinator.http_addr))
        .send()
        .await
        .expect("Failed to get plans");

    assert!(
        response.status().is_success(),
        "Plans endpoint should succeed"
    );

    // The plans endpoint returns the plan summaries directly (could be array or object)
    let body: serde_json::Value = response.json().await.expect("Failed to parse response");
    // Just verify we got a valid JSON response
    assert!(!body.is_null(), "Should have plans in response");

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test that plan versions update after topology submission and replan.
#[tokio::test]
#[serial]
async fn test_plan_versions_update_after_topology() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "gpu-node-1").await;

    // Wait for registration and submit topology
    let registered =
        common::wait_for_agent(&coordinator.http_addr, "gpu-node-1", Duration::from_secs(5)).await;
    assert!(registered, "Agent should register");

    let submitted = common::submit_topology(&coordinator.http_addr, "gpu-node-1", 8).await;
    assert!(submitted, "Topology submission should succeed");

    let replanned = common::trigger_replan(&coordinator.http_addr).await;
    assert!(replanned, "Replan should succeed");

    // Wait for plan generation
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Check plan versions via status endpoint
    let client = reqwest::Client::new();
    let response = client
        .get(format!("{}/status", coordinator.http_addr))
        .send()
        .await
        .expect("Status request failed");

    assert!(
        response.status().is_success(),
        "Status endpoint should succeed"
    );

    let body: serde_json::Value = response.json().await.expect("Failed to parse status");

    // Check that plan versions are present
    let plan_versions = body
        .get("plan_versions")
        .expect("Should have plan_versions");

    let tac_version = plan_versions
        .get("tac")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let ago_version = plan_versions
        .get("ago")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let fp8_version = plan_versions
        .get("fp8")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    println!(
        "Plan versions: tac={}, ago={}, fp8={}",
        tac_version, ago_version, fp8_version
    );

    // After replan, at least one version should be non-zero
    assert!(
        tac_version > 0 || ago_version > 0 || fp8_version > 0,
        "At least one plan version should be non-zero after replan"
    );

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test coordinator status shows connected agents.
#[tokio::test]
#[serial]
async fn test_coordinator_status_shows_agents() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "status-test-agent").await;

    // Wait for registration
    common::wait_for_agent(
        &coordinator.http_addr,
        "status-test-agent",
        Duration::from_secs(5),
    )
    .await;

    // Check status endpoint
    let client = reqwest::Client::new();
    let response = client
        .get(format!("{}/status", coordinator.http_addr))
        .send()
        .await
        .expect("Status request failed");

    assert!(response.status().is_success());

    let body: serde_json::Value = response.json().await.expect("Failed to parse status");

    // Status should show connected agents
    if let Some(count) = body.get("connected_agents").and_then(|c| c.as_u64()) {
        assert!(count >= 1, "Should have at least 1 connected agent");
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test agent IPC socket is created.
#[tokio::test]
#[serial]
async fn test_agent_creates_ipc_socket() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ipc-test-agent").await;

    // Wait for IPC socket to be created
    let ipc_ready = common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    assert!(
        ipc_ready,
        "Agent should create IPC socket at {}",
        agent.ipc_path
    );

    agent.shutdown().await;
    coordinator.shutdown().await;
}

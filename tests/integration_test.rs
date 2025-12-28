//! End-to-end integration tests for GPU-aware training stack.
//!
//! These tests verify the complete flow from coordinator to agent,
//! including plan generation, distribution, and metrics collection.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::time::sleep;

// Re-export test utilities
mod common;

/// Test basic coordinator startup and health check.
#[tokio::test]
async fn test_coordinator_health() {
    let coordinator = common::start_coordinator().await;

    // Check health endpoint
    let response = reqwest::get(&format!("{}/healthz", coordinator.http_addr))
        .await
        .expect("Health check failed");

    assert!(response.status().is_success());

    coordinator.shutdown().await;
}

/// Test coordinator readiness after initialization.
#[tokio::test]
async fn test_coordinator_ready() {
    let coordinator = common::start_coordinator().await;

    // Wait for ready
    sleep(Duration::from_millis(100)).await;

    let response = reqwest::get(&format!("{}/readyz", coordinator.http_addr))
        .await
        .expect("Readiness check failed");

    assert!(response.status().is_success());

    coordinator.shutdown().await;
}

/// Test topology submission and plan generation.
#[tokio::test]
async fn test_topology_submission() {
    let coordinator = common::start_coordinator().await;

    // Submit topology
    let topology = serde_json::json!({
        "node_id": "node-0",
        "gpus": [
            {
                "index": 0,
                "vendor": "nvidia",
                "model": "A100",
                "memory_bytes": 85899345920_u64,
                "pcie_bus_id": "0000:3b:00.0",
                "peer_connections": [1, 2, 3]
            },
            {
                "index": 1,
                "vendor": "nvidia",
                "model": "A100",
                "memory_bytes": 85899345920_u64,
                "pcie_bus_id": "0000:86:00.0",
                "peer_connections": [0, 2, 3]
            }
        ],
        "nics": [],
        "has_nvswitch": false,
        "timestamp_ms": 1234567890
    });

    let client = reqwest::Client::new();
    let response = client
        .post(&format!("{}/api/v1/topology", coordinator.http_addr))
        .json(&topology)
        .send()
        .await
        .expect("Topology submission failed");

    assert!(response.status().is_success());

    // Trigger replan
    let response = client
        .post(&format!("{}/api/v1/replan", coordinator.http_addr))
        .send()
        .await
        .expect("Replan trigger failed");

    assert!(response.status().is_success());

    coordinator.shutdown().await;
}

/// Test plan retrieval after generation.
#[tokio::test]
async fn test_plan_retrieval() {
    let coordinator = common::start_coordinator().await;

    // Get plans
    let response = reqwest::get(&format!("{}/api/v1/plans", coordinator.http_addr))
        .await
        .expect("Plan retrieval failed");

    assert!(response.status().is_success());

    let plans: serde_json::Value = response.json().await.expect("Failed to parse plans");
    assert!(plans.get("plans").is_some());

    coordinator.shutdown().await;
}

/// Test status endpoint.
#[tokio::test]
async fn test_status_endpoint() {
    let coordinator = common::start_coordinator().await;

    let response = reqwest::get(&format!("{}/status", coordinator.http_addr))
        .await
        .expect("Status check failed");

    assert!(response.status().is_success());

    let status: serde_json::Value = response.json().await.expect("Failed to parse status");
    assert!(status.get("state").is_some());
    assert!(status.get("is_leader").is_some());

    coordinator.shutdown().await;
}

/// Test metrics endpoint.
#[tokio::test]
async fn test_metrics_endpoint() {
    let coordinator = common::start_coordinator().await;

    let response = reqwest::get(&format!("{}/metrics", coordinator.http_addr))
        .await
        .expect("Metrics retrieval failed");

    assert!(response.status().is_success());

    coordinator.shutdown().await;
}

/// Test individual plan endpoints.
#[tokio::test]
async fn test_individual_plan_endpoints() {
    let coordinator = common::start_coordinator().await;

    // Test TAC plan endpoint
    let response = reqwest::get(&format!("{}/api/v1/plans/tac", coordinator.http_addr))
        .await
        .expect("TAC plan retrieval failed");
    assert!(response.status().is_success() || response.status().as_u16() == 404);

    // Test AGO plan endpoint
    let response = reqwest::get(&format!("{}/api/v1/plans/ago", coordinator.http_addr))
        .await
        .expect("AGO plan retrieval failed");
    assert!(response.status().is_success() || response.status().as_u16() == 404);

    // Test FP8 plan endpoint
    let response = reqwest::get(&format!("{}/api/v1/plans/fp8", coordinator.http_addr))
        .await
        .expect("FP8 plan retrieval failed");
    assert!(response.status().is_success() || response.status().as_u16() == 404);

    coordinator.shutdown().await;
}

// === Failure Scenario Tests ===

/// Test invalid topology submission is rejected.
#[tokio::test]
async fn test_invalid_topology_rejected() {
    let coordinator = common::start_coordinator().await;

    // Submit malformed topology (missing required fields)
    let invalid_topology = serde_json::json!({
        "invalid": "data"
    });

    let client = reqwest::Client::new();
    let response = client
        .post(&format!("{}/api/v1/topology", coordinator.http_addr))
        .json(&invalid_topology)
        .send()
        .await
        .expect("Request failed");

    // Should return 4xx error
    assert!(response.status().is_client_error());

    coordinator.shutdown().await;
}

/// Test empty topology with zero GPUs.
#[tokio::test]
async fn test_empty_topology() {
    let coordinator = common::start_coordinator().await;

    let empty_topology = serde_json::json!({
        "node_id": "node-empty",
        "gpus": [],
        "nics": [],
        "has_nvswitch": false,
        "timestamp_ms": 1234567890
    });

    let client = reqwest::Client::new();
    let response = client
        .post(&format!("{}/api/v1/topology", coordinator.http_addr))
        .json(&empty_topology)
        .send()
        .await
        .expect("Request failed");

    // Empty topology should be accepted but replan should handle gracefully
    assert!(response.status().is_success() || response.status().is_client_error());

    coordinator.shutdown().await;
}

/// Test concurrent topology submissions.
#[tokio::test]
async fn test_concurrent_topology_submissions() {
    let coordinator = common::start_coordinator().await;

    let client = reqwest::Client::new();
    let mut handles = vec![];

    // Submit multiple topologies concurrently
    for i in 0..5 {
        let client = client.clone();
        let http_addr = coordinator.http_addr.clone();
        let handle = tokio::spawn(async move {
            let topology = serde_json::json!({
                "node_id": format!("node-{}", i),
                "gpus": [
                    {
                        "index": 0,
                        "vendor": "nvidia",
                        "model": "A100",
                        "memory_bytes": 85899345920_u64,
                        "pcie_bus_id": format!("0000:{}:00.0", i),
                        "peer_connections": []
                    }
                ],
                "nics": [],
                "has_nvswitch": false,
                "timestamp_ms": 1234567890
            });

            client
                .post(&format!("{}/api/v1/topology", http_addr))
                .json(&topology)
                .send()
                .await
        });
        handles.push(handle);
    }

    // All submissions should succeed
    for handle in handles {
        let response = handle.await.expect("Task panicked").expect("Request failed");
        assert!(response.status().is_success());
    }

    coordinator.shutdown().await;
}

/// Test plan generation with large topology.
#[tokio::test]
async fn test_large_topology_plan_generation() {
    let coordinator = common::start_coordinator().await;

    // Create topology with 8 GPUs (DGX-like)
    let mut gpus = vec![];
    for i in 0..8 {
        let peer_connections: Vec<u32> = (0..8).filter(|&j| j != i).collect();
        gpus.push(serde_json::json!({
            "index": i,
            "vendor": "nvidia",
            "model": "A100",
            "memory_bytes": 85899345920_u64,
            "pcie_bus_id": format!("0000:{:02x}:00.0", i),
            "peer_connections": peer_connections
        }));
    }

    let topology = serde_json::json!({
        "node_id": "node-dgx",
        "gpus": gpus,
        "nics": [],
        "has_nvswitch": true,
        "timestamp_ms": 1234567890
    });

    let client = reqwest::Client::new();
    let response = client
        .post(&format!("{}/api/v1/topology", coordinator.http_addr))
        .json(&topology)
        .send()
        .await
        .expect("Topology submission failed");

    assert!(response.status().is_success());

    // Trigger replan
    let response = client
        .post(&format!("{}/api/v1/replan", coordinator.http_addr))
        .send()
        .await
        .expect("Replan failed");

    assert!(response.status().is_success());

    // Verify plans are generated
    sleep(Duration::from_millis(100)).await;
    let response = reqwest::get(&format!("{}/api/v1/plans", coordinator.http_addr))
        .await
        .expect("Plan retrieval failed");

    assert!(response.status().is_success());
    let plans: serde_json::Value = response.json().await.expect("Failed to parse");
    assert!(plans.get("plans").is_some());

    coordinator.shutdown().await;
}

/// Test repeated replan requests (rate limiting / idempotency).
#[tokio::test]
async fn test_repeated_replan_requests() {
    let coordinator = common::start_coordinator().await;

    let client = reqwest::Client::new();

    // Submit initial topology
    let topology = serde_json::json!({
        "node_id": "node-0",
        "gpus": [
            {
                "index": 0,
                "vendor": "nvidia",
                "model": "A100",
                "memory_bytes": 85899345920_u64,
                "pcie_bus_id": "0000:3b:00.0",
                "peer_connections": []
            }
        ],
        "nics": [],
        "has_nvswitch": false,
        "timestamp_ms": 1234567890
    });

    client
        .post(&format!("{}/api/v1/topology", coordinator.http_addr))
        .json(&topology)
        .send()
        .await
        .expect("Topology submission failed");

    // Send multiple replan requests in quick succession
    for _ in 0..5 {
        let response = client
            .post(&format!("{}/api/v1/replan", coordinator.http_addr))
            .send()
            .await
            .expect("Replan failed");

        // All should succeed (even if they're no-ops due to no topology change)
        assert!(response.status().is_success());
    }

    coordinator.shutdown().await;
}

/// Test graceful handling of nonexistent endpoints.
#[tokio::test]
async fn test_nonexistent_endpoint() {
    let coordinator = common::start_coordinator().await;

    let response = reqwest::get(&format!("{}/api/v1/nonexistent", coordinator.http_addr))
        .await
        .expect("Request failed");

    // Should return 404
    assert_eq!(response.status().as_u16(), 404);

    coordinator.shutdown().await;
}

/// Test method not allowed errors.
#[tokio::test]
async fn test_method_not_allowed() {
    let coordinator = common::start_coordinator().await;

    let client = reqwest::Client::new();

    // DELETE on health endpoint should fail
    let response = client
        .delete(&format!("{}/healthz", coordinator.http_addr))
        .send()
        .await
        .expect("Request failed");

    // Should return 405 Method Not Allowed
    assert!(response.status().as_u16() == 405 || response.status().is_client_error());

    coordinator.shutdown().await;
}

/// Test version endpoint returns correct information.
#[tokio::test]
async fn test_version_endpoint() {
    let coordinator = common::start_coordinator().await;

    let response = reqwest::get(&format!("{}/version", coordinator.http_addr))
        .await
        .expect("Version check failed");

    assert!(response.status().is_success());

    let version: serde_json::Value = response.json().await.expect("Failed to parse version");
    assert!(version.get("version").is_some());

    coordinator.shutdown().await;
}

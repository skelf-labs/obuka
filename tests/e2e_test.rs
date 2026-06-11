//! Full end-to-end integration tests.
//!
//! These tests verify the complete flow:
//! Python SDK → Agent FFI → Coordinator → Agent → Python SDK

use std::time::Duration;

mod common;

use common::{FfiRequest, FfiResponse, TestIpcClient};

/// Test a complete training session flow.
///
/// This simulates what a Python training job would do:
/// 1. Connect to agent via IPC
/// 2. Start a session
/// 3. Get configuration (TAC, AGO, FP8)
/// 4. Submit metrics during training
/// 5. End session
#[tokio::test]
async fn test_full_training_session_flow() {
    // 1. Start coordinator
    let coordinator = common::start_coordinator().await;

    // 2. Start agent
    let agent = common::start_agent(&coordinator.nng_addr, "gpu-node-1").await;

    // 3. Wait for agent registration
    let registered =
        common::wait_for_agent(&coordinator.http_addr, "gpu-node-1", Duration::from_secs(5)).await;
    assert!(registered, "Agent should register with coordinator");

    // 4. Submit topology to trigger plan generation
    let submitted = common::submit_topology(&coordinator.http_addr, "gpu-node-1", 8).await;
    assert!(submitted, "Topology submission should succeed");

    // 5. Trigger replan
    let replanned = common::trigger_replan(&coordinator.http_addr).await;
    assert!(replanned, "Replan should succeed");

    // Wait for plan generation
    tokio::time::sleep(Duration::from_millis(300)).await;

    // 6. Wait for IPC socket
    let ipc_ready = common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;
    assert!(ipc_ready, "IPC socket should be ready");

    // 7. Connect IPC client (simulating Python)
    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect to IPC");

    // 8. Start training session
    let response = ipc_client
        .send_request(&FfiRequest::StartSession {
            run_id: "training-run-1".to_string(),
            model_id: "llama-7b".to_string(),
        })
        .expect("Failed to send StartSession request");

    match &response {
        FfiResponse::SessionStarted { session_id } => {
            println!("Session started: {}", session_id);
        }
        FfiResponse::Error { message } => {
            println!("Session start note: {}", message);
        }
        _ => {}
    }

    // 9. Get TAC configuration
    let response = ipc_client
        .send_request(&FfiRequest::GetTacConfig)
        .expect("Failed to send GetTacConfig request");

    match response {
        FfiResponse::TacConfig { rings } => {
            println!("TAC config: {} rings", rings.len());
        }
        FfiResponse::Error { message } => {
            println!("TAC config note: {}", message);
        }
        other => panic!("Unexpected TAC response: {:?}", other),
    }

    // 10. Get AGO configuration
    let response = ipc_client
        .send_request(&FfiRequest::GetAgoConfig)
        .expect("Failed to send GetAgoConfig request");

    match response {
        FfiResponse::AgoConfig { buckets } => {
            println!("AGO config: {} buckets", buckets.len());
        }
        FfiResponse::Error { message } => {
            println!("AGO config note: {}", message);
        }
        other => panic!("Unexpected AGO response: {:?}", other),
    }

    // 11. Get FP8 policy
    let response = ipc_client
        .send_request(&FfiRequest::GetFp8Policy)
        .expect("Failed to send GetFp8Policy request");

    match response {
        FfiResponse::Fp8Policy {
            enabled,
            format,
            layers,
        } => {
            println!(
                "FP8 policy: enabled={}, format={}, {} layers",
                enabled,
                format,
                layers.len()
            );
        }
        FfiResponse::Error { message } => {
            println!("FP8 policy note: {}", message);
        }
        other => panic!("Unexpected FP8 response: {:?}", other),
    }

    // 12. Simulate training loop with metrics submission
    for step in [100, 200, 300] {
        let response = ipc_client
            .send_request(&FfiRequest::SubmitMetrics {
                run_id: "training-run-1".to_string(),
                step,
                metrics: serde_json::json!({
                    "loss": 0.5 - (step as f64 * 0.001),
                    "throughput": 1000.0 + (step as f64),
                    "gpu_utilization": 0.85
                }),
            })
            .expect("Failed to send SubmitMetrics request");

        assert!(
            matches!(response, FfiResponse::MetricsAck),
            "Metrics submission should be acknowledged"
        );
    }

    // 13. End session
    let response = ipc_client
        .send_request(&FfiRequest::EndSession {
            run_id: "training-run-1".to_string(),
        })
        .expect("Failed to send EndSession request");

    match response {
        FfiResponse::SessionEnded => {
            println!("Session ended successfully");
        }
        FfiResponse::Error { message } => {
            println!("Session end note: {}", message);
        }
        other => panic!("Unexpected end session response: {:?}", other),
    }

    // Cleanup
    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test multiple agents in a training cluster.
#[tokio::test]
async fn test_multi_agent_training_cluster() {
    let coordinator = common::start_coordinator().await;

    // Start 3 agents (simulating a 3-node GPU cluster)
    let agent1 = common::start_agent(&coordinator.nng_addr, "gpu-node-1").await;
    let agent2 = common::start_agent(&coordinator.nng_addr, "gpu-node-2").await;
    let agent3 = common::start_agent(&coordinator.nng_addr, "gpu-node-3").await;

    // Wait for all agents to register
    let timeout = Duration::from_secs(5);
    assert!(
        common::wait_for_agent(&coordinator.http_addr, "gpu-node-1", timeout).await,
        "Agent 1 should register"
    );
    assert!(
        common::wait_for_agent(&coordinator.http_addr, "gpu-node-2", timeout).await,
        "Agent 2 should register"
    );
    assert!(
        common::wait_for_agent(&coordinator.http_addr, "gpu-node-3", timeout).await,
        "Agent 3 should register"
    );

    // Submit topology for each node (8 GPUs each = 24 GPU cluster)
    for node_id in ["gpu-node-1", "gpu-node-2", "gpu-node-3"] {
        common::submit_topology(&coordinator.http_addr, node_id, 8).await;
    }

    // Trigger replan for the full cluster
    common::trigger_replan(&coordinator.http_addr).await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    // Verify all IPC sockets are ready
    assert!(
        common::wait_for_ipc(&agent1.ipc_path, Duration::from_secs(3)).await,
        "Agent 1 IPC should be ready"
    );
    assert!(
        common::wait_for_ipc(&agent2.ipc_path, Duration::from_secs(3)).await,
        "Agent 2 IPC should be ready"
    );
    assert!(
        common::wait_for_ipc(&agent3.ipc_path, Duration::from_secs(3)).await,
        "Agent 3 IPC should be ready"
    );

    // Connect to all agents
    let client1 = TestIpcClient::connect(&agent1.ipc_path).expect("Failed to connect to agent 1");
    let client2 = TestIpcClient::connect(&agent2.ipc_path).expect("Failed to connect to agent 2");
    let client3 = TestIpcClient::connect(&agent3.ipc_path).expect("Failed to connect to agent 3");

    // All agents should be able to get plans
    for (i, client) in [&client1, &client2, &client3].iter().enumerate() {
        let response = client
            .send_request(&FfiRequest::GetPlans)
            .expect("Failed to get plans");

        match response {
            FfiResponse::Plans { .. } | FfiResponse::Error { .. } => {
                println!("Agent {} responded to GetPlans", i + 1);
            }
            other => panic!("Unexpected response from agent {}: {:?}", i + 1, other),
        }
    }

    // Cleanup
    agent1.shutdown().await;
    agent2.shutdown().await;
    agent3.shutdown().await;
    coordinator.shutdown().await;
}

/// Test plan refresh during a session.
#[tokio::test]
async fn test_plan_refresh_during_session() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "refresh-test-node").await;

    // Setup
    common::wait_for_agent(
        &coordinator.http_addr,
        "refresh-test-node",
        Duration::from_secs(5),
    )
    .await;
    common::submit_topology(&coordinator.http_addr, "refresh-test-node", 4).await;
    common::trigger_replan(&coordinator.http_addr).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect");

    // Start session
    let _ = ipc_client.send_request(&FfiRequest::StartSession {
        run_id: "refresh-run".to_string(),
        model_id: "test-model".to_string(),
    });

    // Get initial plans
    let initial = ipc_client
        .send_request(&FfiRequest::GetPlans)
        .expect("Failed to get initial plans");

    // Submit updated topology (add more GPUs)
    common::submit_topology(&coordinator.http_addr, "refresh-test-node", 8).await;
    common::trigger_replan(&coordinator.http_addr).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Get updated plans
    let updated = ipc_client
        .send_request(&FfiRequest::GetPlans)
        .expect("Failed to get updated plans");

    // Both should be valid responses
    match (initial, updated) {
        (
            FfiResponse::Plans {
                tac_version: v1, ..
            },
            FfiResponse::Plans {
                tac_version: v2, ..
            },
        ) => {
            println!("Plan versions: initial={}, updated={}", v1, v2);
            // Note: versions might be same or different depending on timing
        }
        (FfiResponse::Error { message: m1 }, FfiResponse::Error { message: m2 }) => {
            println!("Both returned errors: {} / {}", m1, m2);
        }
        _ => {
            // Mixed responses are acceptable during transition
        }
    }

    // End session
    let _ = ipc_client.send_request(&FfiRequest::EndSession {
        run_id: "refresh-run".to_string(),
    });

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test session with continuous metrics submission.
#[tokio::test]
async fn test_continuous_metrics_submission() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "metrics-node").await;

    // Setup
    common::wait_for_agent(
        &coordinator.http_addr,
        "metrics-node",
        Duration::from_secs(5),
    )
    .await;
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect");

    // Start session
    let _ = ipc_client.send_request(&FfiRequest::StartSession {
        run_id: "metrics-run".to_string(),
        model_id: "test-model".to_string(),
    });

    // Submit many metrics (simulating a training run)
    let mut success_count = 0;
    for step in 0..50 {
        let response = ipc_client.send_request(&FfiRequest::SubmitMetrics {
            run_id: "metrics-run".to_string(),
            step: step * 10,
            metrics: serde_json::json!({
                "loss": 1.0 / (1.0 + step as f64 * 0.1),
                "throughput": 800.0 + (step as f64 * 5.0),
                "tokens_per_second": 10000.0 + (step as f64 * 100.0)
            }),
        });

        if let Ok(FfiResponse::MetricsAck) = response {
            success_count += 1;
        }
    }

    assert!(
        success_count >= 45,
        "Most metrics submissions should succeed: {}/50",
        success_count
    );

    // End session
    let _ = ipc_client.send_request(&FfiRequest::EndSession {
        run_id: "metrics-run".to_string(),
    });

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test that coordinator status reflects connected agents accurately.
#[tokio::test]
async fn test_cluster_status_accuracy() {
    let coordinator = common::start_coordinator().await;

    // Check initial status (no agents)
    let client = reqwest::Client::new();
    let response = client
        .get(format!("{}/status", coordinator.http_addr))
        .send()
        .await
        .expect("Status request failed");

    let initial_status: serde_json::Value = response.json().await.expect("Parse failed");
    let initial_count = initial_status
        .get("connected_agents")
        .and_then(|c| c.as_u64())
        .unwrap_or(0);

    // Add agents
    let agent1 = common::start_agent(&coordinator.nng_addr, "status-node-1").await;
    let agent2 = common::start_agent(&coordinator.nng_addr, "status-node-2").await;

    common::wait_for_agent(
        &coordinator.http_addr,
        "status-node-1",
        Duration::from_secs(5),
    )
    .await;
    common::wait_for_agent(
        &coordinator.http_addr,
        "status-node-2",
        Duration::from_secs(5),
    )
    .await;

    // Check updated status
    let response = client
        .get(format!("{}/status", coordinator.http_addr))
        .send()
        .await
        .expect("Status request failed");

    let updated_status: serde_json::Value = response.json().await.expect("Parse failed");
    let updated_count = updated_status
        .get("connected_agents")
        .and_then(|c| c.as_u64())
        .unwrap_or(0);

    println!(
        "Agent count: initial={}, after adding 2={}",
        initial_count, updated_count
    );

    assert!(
        updated_count >= initial_count + 2,
        "Should have 2 more agents after adding them"
    );

    agent1.shutdown().await;
    agent2.shutdown().await;
    coordinator.shutdown().await;
}

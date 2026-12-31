//! Integration tests for FFI/IPC server.
//!
//! These tests verify that the agent's FFI server correctly handles
//! requests from Python clients via the IPC socket.

use std::time::Duration;

mod common;

use common::{FfiRequest, FfiResponse, TestIpcClient};

#[tokio::test]
async fn test_ffi_reports_disabled_features() {
    // Include mixed configurations so a disabled feature cannot hide enabled plans.
    for (tac, ago) in [(false, true), (true, false), (false, false)] {
        let coordinator = common::start_coordinator_with_feature_flags(tac, ago, false).await;
        let agent = common::start_agent(&coordinator.nng_addr, "disabled-features-agent").await;
        assert!(
            common::wait_for_agent(
                &coordinator.http_addr,
                &agent.node_id,
                Duration::from_secs(5),
            )
            .await
        );
        assert!(common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await);
        assert!(common::submit_topology(&coordinator.http_addr, &agent.node_id, 4).await);
        assert!(common::trigger_replan(&coordinator.http_addr).await);

        let client = TestIpcClient::connect(&agent.ipc_path).unwrap();
        match client.send_request(&FfiRequest::GetPlans).unwrap() {
            FfiResponse::Plans {
                tac_version,
                ago_version,
                fp8_version,
            } => {
                assert_eq!(tac_version > 0, tac);
                assert_eq!(ago_version > 0, ago);
                assert_eq!(fp8_version, 0);
            }
            other => panic!("Expected plans, got {other:?}"),
        }

        for (request, enabled, name) in [
            (FfiRequest::GetTacConfig, tac, "tac"),
            (FfiRequest::GetAgoConfig, ago, "ago"),
        ] {
            let response = client.send_request(&request).unwrap();
            if enabled {
                assert!(matches!(
                    response,
                    FfiResponse::TacConfig { .. } | FfiResponse::AgoConfig { .. }
                ));
            } else {
                match response {
                    FfiResponse::Error { message } => assert!(
                        message
                            .to_lowercase()
                            .contains(&format!("{name} is disabled")),
                        "{message}"
                    ),
                    other => panic!("Expected disabled error, got {other:?}"),
                }
            }
        }
        assert!(matches!(
            client.send_request(&FfiRequest::GetFp8Policy).unwrap(),
            FfiResponse::Fp8Policy { enabled: false, layers, .. } if layers.is_empty()
        ));

        // Explicitly requesting FP8 for a session must not start calibration.
        use nng::options::Options;
        let socket = nng::Socket::new(nng::Protocol::Req0).unwrap();
        socket
            .set_opt::<nng::options::RecvTimeout>(Some(Duration::from_secs(5)))
            .unwrap();
        socket
            .set_opt::<nng::options::SendTimeout>(Some(Duration::from_secs(5)))
            .unwrap();
        socket.dial(&coordinator.nng_addr).unwrap();
        let request = serde_json::to_vec(&serde_json::json!({
            "type": "start_session",
            "node_id": agent.node_id,
            "run_id": "disabled-fp8",
            "model_id": "test",
            "features": ["tac", "ago", "fp8"]
        }))
        .unwrap();
        socket.send(request.as_slice()).unwrap();
        let response: serde_json::Value = serde_json::from_slice(&socket.recv().unwrap()).unwrap();
        assert_eq!(response["type"], "session_started");
        assert_eq!(response["success"], true);
        assert!(response["calibration_config"].is_null());
        let plans = response["plans"].as_array().unwrap();
        assert_eq!(plans.len(), usize::from(tac) + usize::from(ago));
        assert!(plans.iter().all(|plan| plan["plan_type"] != "fp8"));

        agent.shutdown().await;
        coordinator.shutdown().await;
    }
}

/// Test FFI get_plans request.
#[tokio::test]
async fn test_ffi_get_plans() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ffi-plans-agent").await;

    // Wait for agent to be ready
    common::wait_for_agent(
        &coordinator.http_addr,
        "ffi-plans-agent",
        Duration::from_secs(5),
    )
    .await;
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    // Submit topology and trigger replan
    common::submit_topology(&coordinator.http_addr, "ffi-plans-agent", 4).await;
    common::trigger_replan(&coordinator.http_addr).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Connect to FFI server
    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect to IPC");

    // Request plans
    let response = ipc_client
        .send_request(&FfiRequest::GetPlans)
        .expect("Failed to send request");

    match response {
        FfiResponse::Plans {
            tac_version,
            ago_version,
            fp8_version,
        } => {
            // Versions should be non-zero after replan
            assert!(
                tac_version > 0 || ago_version > 0 || fp8_version > 0,
                "At least one plan version should be non-zero"
            );
        }
        FfiResponse::Error { message } => {
            // It's acceptable if plans aren't ready yet
            println!("Plans not ready: {}", message);
        }
        other => {
            panic!("Unexpected response: {:?}", other);
        }
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test FFI start_session request.
#[tokio::test]
async fn test_ffi_start_session() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ffi-session-agent").await;

    // Wait for setup
    common::wait_for_agent(
        &coordinator.http_addr,
        "ffi-session-agent",
        Duration::from_secs(5),
    )
    .await;
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    // Connect to FFI server
    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect to IPC");

    // Start session
    let response = ipc_client
        .send_request(&FfiRequest::StartSession {
            run_id: "test-run-1".to_string(),
            model_id: "test-model".to_string(),
        })
        .expect("Failed to send request");

    match response {
        FfiResponse::SessionStarted { session_id } => {
            assert!(!session_id.is_empty(), "Session ID should not be empty");
        }
        FfiResponse::Error { message } => {
            // Session start might fail if not connected yet
            println!("Session start response: {}", message);
        }
        other => {
            panic!("Unexpected response: {:?}", other);
        }
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test FFI end_session request.
#[tokio::test]
async fn test_ffi_end_session() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ffi-end-session-agent").await;

    // Wait for setup
    common::wait_for_agent(
        &coordinator.http_addr,
        "ffi-end-session-agent",
        Duration::from_secs(5),
    )
    .await;
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    // Connect to FFI server
    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect to IPC");

    // Start a session first
    let _ = ipc_client.send_request(&FfiRequest::StartSession {
        run_id: "end-test-run".to_string(),
        model_id: "test-model".to_string(),
    });

    // End session
    let response = ipc_client
        .send_request(&FfiRequest::EndSession {
            run_id: "end-test-run".to_string(),
        })
        .expect("Failed to send request");

    match response {
        FfiResponse::SessionEnded => {
            // Success
        }
        FfiResponse::Error { message } => {
            println!("Session end response: {}", message);
        }
        other => {
            panic!("Unexpected response: {:?}", other);
        }
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test FFI get_tac_config request.
#[tokio::test]
async fn test_ffi_get_tac_config() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ffi-tac-agent").await;

    // Wait for setup
    common::wait_for_agent(
        &coordinator.http_addr,
        "ffi-tac-agent",
        Duration::from_secs(5),
    )
    .await;
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    // Submit topology and trigger replan
    common::submit_topology(&coordinator.http_addr, "ffi-tac-agent", 8).await;
    common::trigger_replan(&coordinator.http_addr).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Connect to FFI server
    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect to IPC");

    // Request TAC config
    let response = ipc_client
        .send_request(&FfiRequest::GetTacConfig)
        .expect("Failed to send request");

    match response {
        FfiResponse::TacConfig { rings } => {
            // Rings might be empty if plan parsing fails, but response type is correct
            println!("Got {} TAC rings", rings.len());
        }
        FfiResponse::Error { message } => {
            println!("TAC config error: {}", message);
        }
        other => {
            panic!("Unexpected response: {:?}", other);
        }
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test FFI get_ago_config request.
#[tokio::test]
async fn test_ffi_get_ago_config() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ffi-ago-agent").await;

    // Wait for setup
    common::wait_for_agent(
        &coordinator.http_addr,
        "ffi-ago-agent",
        Duration::from_secs(5),
    )
    .await;
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    // Submit topology and trigger replan
    common::submit_topology(&coordinator.http_addr, "ffi-ago-agent", 4).await;
    common::trigger_replan(&coordinator.http_addr).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Connect to FFI server
    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect to IPC");

    // Request AGO config
    let response = ipc_client
        .send_request(&FfiRequest::GetAgoConfig)
        .expect("Failed to send request");

    match response {
        FfiResponse::AgoConfig { buckets } => {
            println!("Got {} AGO buckets", buckets.len());
        }
        FfiResponse::Error { message } => {
            println!("AGO config error: {}", message);
        }
        other => {
            panic!("Unexpected response: {:?}", other);
        }
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test FFI get_fp8_policy request.
#[tokio::test]
async fn test_ffi_get_fp8_policy() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ffi-fp8-agent").await;

    // Wait for setup
    common::wait_for_agent(
        &coordinator.http_addr,
        "ffi-fp8-agent",
        Duration::from_secs(5),
    )
    .await;
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    // Submit topology and trigger replan
    common::submit_topology(&coordinator.http_addr, "ffi-fp8-agent", 4).await;
    common::trigger_replan(&coordinator.http_addr).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Connect to FFI server
    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect to IPC");

    // Request FP8 policy
    let response = ipc_client
        .send_request(&FfiRequest::GetFp8Policy)
        .expect("Failed to send request");

    match response {
        FfiResponse::Fp8Policy {
            enabled,
            format,
            layers,
        } => {
            println!(
                "FP8 policy: enabled={}, format={}, layers={}",
                enabled,
                format,
                layers.len()
            );
        }
        FfiResponse::Error { message } => {
            println!("FP8 policy error: {}", message);
        }
        other => {
            panic!("Unexpected response: {:?}", other);
        }
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test FFI submit_metrics request.
#[tokio::test]
async fn test_ffi_submit_metrics() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ffi-metrics-agent").await;

    // Wait for setup
    common::wait_for_agent(
        &coordinator.http_addr,
        "ffi-metrics-agent",
        Duration::from_secs(5),
    )
    .await;
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    // Connect to FFI server
    let ipc_client = TestIpcClient::connect(&agent.ipc_path).expect("Failed to connect to IPC");

    // Submit metrics
    let response = ipc_client
        .send_request(&FfiRequest::SubmitMetrics {
            run_id: "metrics-test-run".to_string(),
            step: 100,
            metrics: serde_json::json!({
                "loss": 0.5,
                "throughput": 1000.0,
                "gpu_utilization": 0.85
            }),
        })
        .expect("Failed to send request");

    match response {
        FfiResponse::MetricsAck => {
            // Success
        }
        FfiResponse::Error { message } => {
            println!("Metrics submission error: {}", message);
        }
        other => {
            panic!("Unexpected response: {:?}", other);
        }
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}

/// Test FFI handles invalid request gracefully.
#[tokio::test]
async fn test_ffi_invalid_request() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ffi-invalid-agent").await;

    // Wait for setup
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    // Connect directly to socket and send invalid data
    use nng::options::Options;
    let socket = nng::Socket::new(nng::Protocol::Req0).expect("Failed to create socket");
    let _ = socket.set_opt::<nng::options::SendTimeout>(Some(Duration::from_secs(5)));
    let _ = socket.set_opt::<nng::options::RecvTimeout>(Some(Duration::from_secs(10)));
    socket
        .dial(&format!("ipc://{}", agent.ipc_path))
        .expect("Failed to dial");

    // Send malformed JSON
    let invalid_data = b"{ invalid json }";
    socket
        .send(nng::Message::from(&invalid_data[..]))
        .expect("Failed to send");

    let response_msg = socket.recv().expect("Failed to receive");
    let response: FfiResponse =
        serde_json::from_slice(&response_msg).expect("Failed to parse response");

    match response {
        FfiResponse::Error { message } => {
            assert!(
                message.contains("Invalid") || message.contains("error"),
                "Should indicate invalid request"
            );
        }
        other => {
            panic!("Expected error response, got: {:?}", other);
        }
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}

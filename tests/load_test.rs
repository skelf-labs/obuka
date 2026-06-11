//! Load testing utilities for GPU-aware training stack.
//!
//! These tests measure performance under concurrent load conditions.

use std::time::{Duration, Instant};
use tokio::time::sleep;

mod common;

/// Configuration for load tests.
struct LoadTestConfig {
    /// Number of concurrent requests.
    concurrency: usize,
    /// Total number of requests.
    total_requests: usize,
    /// Request timeout.
    timeout: Duration,
}

impl Default for LoadTestConfig {
    fn default() -> Self {
        Self {
            concurrency: 10,
            total_requests: 100,
            timeout: Duration::from_secs(5),
        }
    }
}

/// Results from a load test run.
#[derive(Debug)]
struct LoadTestResults {
    /// Total requests made.
    total_requests: usize,
    /// Successful requests.
    successful: usize,
    /// Failed requests.
    failed: usize,
    /// Total elapsed time.
    elapsed: Duration,
    /// Average latency in milliseconds.
    avg_latency_ms: f64,
    /// P95 latency in milliseconds.
    p95_latency_ms: f64,
    /// P99 latency in milliseconds.
    p99_latency_ms: f64,
    /// Requests per second.
    rps: f64,
}

impl LoadTestResults {
    fn from_latencies(latencies: Vec<Duration>, elapsed: Duration) -> Self {
        let total_requests = latencies.len();
        let successful = latencies.len();
        let failed = 0;

        let mut latency_ms: Vec<f64> = latencies.iter().map(|d| d.as_secs_f64() * 1000.0).collect();
        latency_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let avg_latency_ms = if latency_ms.is_empty() {
            0.0
        } else {
            latency_ms.iter().sum::<f64>() / latency_ms.len() as f64
        };

        let p95_latency_ms = if latency_ms.is_empty() {
            0.0
        } else {
            let idx = (latency_ms.len() as f64 * 0.95) as usize;
            latency_ms
                .get(idx.min(latency_ms.len() - 1))
                .copied()
                .unwrap_or(0.0)
        };

        let p99_latency_ms = if latency_ms.is_empty() {
            0.0
        } else {
            let idx = (latency_ms.len() as f64 * 0.99) as usize;
            latency_ms
                .get(idx.min(latency_ms.len() - 1))
                .copied()
                .unwrap_or(0.0)
        };

        let rps = if elapsed.as_secs_f64() > 0.0 {
            total_requests as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };

        Self {
            total_requests,
            successful,
            failed,
            elapsed,
            avg_latency_ms,
            p95_latency_ms,
            p99_latency_ms,
            rps,
        }
    }
}

/// Load test for health endpoint (baseline performance).
#[tokio::test]
async fn load_test_health_endpoint() {
    let coordinator = common::start_coordinator().await;
    let config = LoadTestConfig::default();
    let client = reqwest::Client::new();

    let start = Instant::now();
    let mut handles = vec![];

    let mut all_latencies: Vec<Duration> = Vec::new();

    for _ in 0..config.total_requests {
        let client = client.clone();
        let addr = coordinator.http_addr.clone();
        let timeout = config.timeout;

        let handle = tokio::spawn(async move {
            let req_start = Instant::now();
            let result =
                tokio::time::timeout(timeout, client.get(format!("{}/healthz", addr)).send()).await;
            let latency = req_start.elapsed();

            match result {
                Ok(Ok(resp)) if resp.status().is_success() => Some(latency),
                _ => None,
            }
        });
        handles.push(handle);

        // Rate limiting: process batch when we hit concurrency limit
        if handles.len() >= config.concurrency {
            let completed: Vec<_> = futures::future::join_all(handles).await;
            for result in completed {
                if let Ok(Some(latency)) = result {
                    all_latencies.push(latency);
                }
            }
            handles = Vec::new();
        }
    }

    // Wait for remaining
    let remaining: Vec<_> = futures::future::join_all(handles).await;
    let elapsed = start.elapsed();

    for result in remaining {
        if let Ok(Some(latency)) = result {
            all_latencies.push(latency);
        }
    }

    let latencies = all_latencies;

    let results = LoadTestResults::from_latencies(latencies, elapsed);

    println!("\n=== Health Endpoint Load Test ===");
    println!("Total requests: {}", results.total_requests);
    println!("Successful: {}", results.successful);
    println!("Failed: {}", results.failed);
    println!("Elapsed: {:?}", results.elapsed);
    println!("Avg latency: {:.2}ms", results.avg_latency_ms);
    println!("P95 latency: {:.2}ms", results.p95_latency_ms);
    println!("P99 latency: {:.2}ms", results.p99_latency_ms);
    println!("RPS: {:.2}", results.rps);

    // Assert minimum performance
    assert!(results.rps > 10.0, "RPS should be at least 10");
    assert!(
        results.avg_latency_ms < 500.0,
        "Avg latency should be under 500ms"
    );

    coordinator.shutdown().await;
}

/// Load test for topology submission.
#[tokio::test]
async fn load_test_topology_submission() {
    let coordinator = common::start_coordinator().await;
    let client = reqwest::Client::new();

    let concurrency = 5;
    let total = 20;

    let start = Instant::now();
    let mut latencies = vec![];

    for batch in 0..(total / concurrency) {
        let mut handles = vec![];
        for i in 0..concurrency {
            let client = client.clone();
            let addr = coordinator.http_addr.clone();
            let node_id = format!("node-{}-{}", batch, i);

            let handle = tokio::spawn(async move {
                let topology = serde_json::json!({
                    "node_id": node_id,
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

                let req_start = Instant::now();
                let result = client
                    .post(format!("{}/api/v1/topology", addr))
                    .json(&topology)
                    .send()
                    .await;
                let latency = req_start.elapsed();

                match result {
                    Ok(resp) if resp.status().is_success() => Some(latency),
                    _ => None,
                }
            });
            handles.push(handle);
        }

        let results: Vec<_> = futures::future::join_all(handles).await;
        for result in results {
            if let Ok(Some(latency)) = result {
                latencies.push(latency);
            }
        }
    }

    let elapsed = start.elapsed();
    let results = LoadTestResults::from_latencies(latencies, elapsed);

    println!("\n=== Topology Submission Load Test ===");
    println!("Total requests: {}", results.total_requests);
    println!("Successful: {}", results.successful);
    println!("Elapsed: {:?}", results.elapsed);
    println!("Avg latency: {:.2}ms", results.avg_latency_ms);
    println!("P95 latency: {:.2}ms", results.p95_latency_ms);
    println!("RPS: {:.2}", results.rps);

    // Assert minimum performance
    assert!(
        results.successful > 0,
        "At least some requests should succeed"
    );
    assert!(
        results.avg_latency_ms < 1000.0,
        "Avg latency should be under 1s"
    );

    coordinator.shutdown().await;
}

/// Load test for plan retrieval.
#[tokio::test]
async fn load_test_plan_retrieval() {
    let coordinator = common::start_coordinator().await;
    let client = reqwest::Client::new();

    // First submit topology and trigger replan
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
        .post(format!("{}/api/v1/topology", coordinator.http_addr))
        .json(&topology)
        .send()
        .await
        .expect("Topology submission failed");

    client
        .post(format!("{}/api/v1/replan", coordinator.http_addr))
        .send()
        .await
        .expect("Replan failed");

    sleep(Duration::from_millis(100)).await;

    // Now load test plan retrieval
    let total = 50;
    let concurrency = 10;
    let start = Instant::now();
    let mut latencies = vec![];

    for _ in 0..(total / concurrency) {
        let mut handles = vec![];
        for _ in 0..concurrency {
            let client = client.clone();
            let addr = coordinator.http_addr.clone();

            let handle = tokio::spawn(async move {
                let req_start = Instant::now();
                let result = client.get(format!("{}/api/v1/plans", addr)).send().await;
                let latency = req_start.elapsed();

                match result {
                    Ok(resp) if resp.status().is_success() => Some(latency),
                    _ => None,
                }
            });
            handles.push(handle);
        }

        let results: Vec<_> = futures::future::join_all(handles).await;
        for result in results {
            if let Ok(Some(latency)) = result {
                latencies.push(latency);
            }
        }
    }

    let elapsed = start.elapsed();
    let results = LoadTestResults::from_latencies(latencies, elapsed);

    println!("\n=== Plan Retrieval Load Test ===");
    println!("Total requests: {}", results.total_requests);
    println!("Successful: {}", results.successful);
    println!("Elapsed: {:?}", results.elapsed);
    println!("Avg latency: {:.2}ms", results.avg_latency_ms);
    println!("P95 latency: {:.2}ms", results.p95_latency_ms);
    println!("RPS: {:.2}", results.rps);

    assert!(
        results.successful > 0,
        "At least some requests should succeed"
    );

    coordinator.shutdown().await;
}

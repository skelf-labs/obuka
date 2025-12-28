//! GPU and network topology discovery.

use gpu_aware_common::types::{GpuInfo, GpuVendor, NicInfo, TopologySnapshot};
use std::fs;
use std::path::Path;
use tracing::{debug, info, warn};

/// Discover local GPU and network topology.
pub fn discover_topology() -> Result<TopologySnapshot, String> {
    let node_id = get_node_id();
    let mut snapshot = TopologySnapshot::new(node_id);

    // Discover GPUs
    snapshot.gpus = discover_gpus()?;

    // Discover NICs
    snapshot.nics = discover_nics();

    // Check for NVSwitch
    snapshot.has_nvswitch = check_nvswitch();

    // Build NUMA mapping
    snapshot.numa_mapping = build_numa_mapping(&snapshot.gpus);

    // Compute hash
    snapshot.compute_hash();

    info!(
        gpus = snapshot.gpus.len(),
        nics = snapshot.nics.len(),
        nvswitch = snapshot.has_nvswitch,
        "Topology discovery complete"
    );

    Ok(snapshot)
}

/// Get node identifier (hostname).
fn get_node_id() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| fs::read_to_string("/etc/hostname").map(|s| s.trim().to_string()))
        .unwrap_or_else(|_| "unknown".to_string())
}

/// Discover GPUs on the system.
fn discover_gpus() -> Result<Vec<GpuInfo>, String> {
    let mut gpus = Vec::new();

    // Try NVIDIA GPUs first
    if let Ok(nvidia_gpus) = discover_nvidia_gpus() {
        gpus.extend(nvidia_gpus);
    }

    // Try AMD GPUs
    if let Ok(amd_gpus) = discover_amd_gpus() {
        gpus.extend(amd_gpus);
    }

    // Try Intel GPUs
    if let Ok(intel_gpus) = discover_intel_gpus() {
        gpus.extend(intel_gpus);
    }

    if gpus.is_empty() {
        warn!("No GPUs discovered");
    }

    Ok(gpus)
}

/// Discover NVIDIA GPUs using sysfs/proc.
fn discover_nvidia_gpus() -> Result<Vec<GpuInfo>, String> {
    let mut gpus = Vec::new();

    // Check for nvidia-smi or /proc/driver/nvidia
    let nvidia_path = Path::new("/proc/driver/nvidia/gpus");
    if nvidia_path.exists() {
        if let Ok(entries) = fs::read_dir(nvidia_path) {
            for (index, entry) in entries.flatten().enumerate() {
                let path = entry.path();
                let bus_id = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string();

                // Try to get more info from information file
                let info_path = path.join("information");
                let (model, memory) = if info_path.exists() {
                    parse_nvidia_info(&info_path)
                } else {
                    ("Unknown".to_string(), 0)
                };

                gpus.push(GpuInfo {
                    index: index as u32,
                    vendor: GpuVendor::Nvidia,
                    model,
                    memory_bytes: memory,
                    pcie_bus_id: bus_id,
                    peer_connections: Vec::new(),
                });
            }
        }
    }

    // Fallback: check /sys/class/drm for nvidia devices
    if gpus.is_empty() {
        let drm_path = Path::new("/sys/class/drm");
        if drm_path.exists() {
            if let Ok(entries) = fs::read_dir(drm_path) {
                let mut index = 0;
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if name.starts_with("card") && !name.contains('-') {
                        let device_path = entry.path().join("device");
                        if let Ok(vendor) = fs::read_to_string(device_path.join("vendor")) {
                            // NVIDIA vendor ID is 0x10de
                            if vendor.trim() == "0x10de" {
                                let bus_id = get_pcie_bus_id(&device_path);
                                gpus.push(GpuInfo {
                                    index,
                                    vendor: GpuVendor::Nvidia,
                                    model: "NVIDIA GPU".to_string(),
                                    memory_bytes: 0,
                                    pcie_bus_id: bus_id,
                                    peer_connections: Vec::new(),
                                });
                                index += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    debug!(count = gpus.len(), "Discovered NVIDIA GPUs");
    Ok(gpus)
}

/// Parse NVIDIA GPU information file.
fn parse_nvidia_info(path: &Path) -> (String, u64) {
    let content = fs::read_to_string(path).unwrap_or_default();
    let mut model = "Unknown".to_string();
    let memory: u64 = 0;

    for line in content.lines() {
        if line.starts_with("Model:") {
            model = line.trim_start_matches("Model:").trim().to_string();
        }
        // Memory info might be in different format
    }

    (model, memory)
}

/// Discover AMD GPUs.
fn discover_amd_gpus() -> Result<Vec<GpuInfo>, String> {
    let mut gpus = Vec::new();

    let drm_path = Path::new("/sys/class/drm");
    if drm_path.exists() {
        if let Ok(entries) = fs::read_dir(drm_path) {
            let mut index = 0;
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with("card") && !name.contains('-') {
                    let device_path = entry.path().join("device");
                    if let Ok(vendor) = fs::read_to_string(device_path.join("vendor")) {
                        // AMD vendor ID is 0x1002
                        if vendor.trim() == "0x1002" {
                            let bus_id = get_pcie_bus_id(&device_path);
                            let memory = get_amd_memory(&device_path);
                            gpus.push(GpuInfo {
                                index,
                                vendor: GpuVendor::Amd,
                                model: "AMD GPU".to_string(),
                                memory_bytes: memory,
                                pcie_bus_id: bus_id,
                                peer_connections: Vec::new(),
                            });
                            index += 1;
                        }
                    }
                }
            }
        }
    }

    debug!(count = gpus.len(), "Discovered AMD GPUs");
    Ok(gpus)
}

/// Get AMD GPU memory from sysfs.
fn get_amd_memory(device_path: &Path) -> u64 {
    let mem_path = device_path.join("mem_info_vram_total");
    fs::read_to_string(mem_path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

/// Discover Intel GPUs.
fn discover_intel_gpus() -> Result<Vec<GpuInfo>, String> {
    let mut gpus = Vec::new();

    let drm_path = Path::new("/sys/class/drm");
    if drm_path.exists() {
        if let Ok(entries) = fs::read_dir(drm_path) {
            let mut index = 0;
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with("card") && !name.contains('-') {
                    let device_path = entry.path().join("device");
                    if let Ok(vendor) = fs::read_to_string(device_path.join("vendor")) {
                        // Intel vendor ID is 0x8086
                        if vendor.trim() == "0x8086" {
                            let bus_id = get_pcie_bus_id(&device_path);
                            gpus.push(GpuInfo {
                                index,
                                vendor: GpuVendor::Intel,
                                model: "Intel GPU".to_string(),
                                memory_bytes: 0,
                                pcie_bus_id: bus_id,
                                peer_connections: Vec::new(),
                            });
                            index += 1;
                        }
                    }
                }
            }
        }
    }

    debug!(count = gpus.len(), "Discovered Intel GPUs");
    Ok(gpus)
}

/// Get PCIe bus ID from device path.
fn get_pcie_bus_id(device_path: &Path) -> String {
    device_path
        .canonicalize()
        .ok()
        .and_then(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

/// Discover network interfaces.
fn discover_nics() -> Vec<NicInfo> {
    let mut nics = Vec::new();

    // Check for InfiniBand interfaces
    let ib_path = Path::new("/sys/class/infiniband");
    if ib_path.exists() {
        if let Ok(entries) = fs::read_dir(ib_path) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let device_path = entry.path().join("device");
                let bus_id = get_pcie_bus_id(&device_path);

                // Get speed from ports
                let speed = get_ib_speed(&entry.path());

                nics.push(NicInfo {
                    name,
                    nic_type: "InfiniBand".to_string(),
                    speed_gbps: speed,
                    pcie_bus_id: bus_id,
                    numa_node: get_numa_node(&device_path),
                });
            }
        }
    }

    // Check for high-speed ethernet (RoCE capable)
    let net_path = Path::new("/sys/class/net");
    if net_path.exists() {
        if let Ok(entries) = fs::read_dir(net_path) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name == "lo" {
                    continue;
                }

                let speed_path = entry.path().join("speed");
                if let Ok(speed_str) = fs::read_to_string(&speed_path) {
                    if let Ok(speed_mbps) = speed_str.trim().parse::<u32>() {
                        // Only include high-speed interfaces (>=25 Gbps)
                        if speed_mbps >= 25000 {
                            let device_path = entry.path().join("device");
                            let bus_id = get_pcie_bus_id(&device_path);

                            nics.push(NicInfo {
                                name,
                                nic_type: "Ethernet".to_string(),
                                speed_gbps: speed_mbps / 1000,
                                pcie_bus_id: bus_id,
                                numa_node: get_numa_node(&device_path),
                            });
                        }
                    }
                }
            }
        }
    }

    debug!(count = nics.len(), "Discovered NICs");
    nics
}

/// Get InfiniBand port speed.
fn get_ib_speed(ib_path: &Path) -> u32 {
    let ports_path = ib_path.join("ports");
    if let Ok(entries) = fs::read_dir(ports_path) {
        for entry in entries.flatten() {
            let rate_path = entry.path().join("rate");
            if let Ok(rate) = fs::read_to_string(rate_path) {
                // Parse rate like "400 Gb/sec"
                if let Some(speed) = rate.split_whitespace().next() {
                    if let Ok(gbps) = speed.parse::<u32>() {
                        return gbps;
                    }
                }
            }
        }
    }
    0
}

/// Get NUMA node for a device.
fn get_numa_node(device_path: &Path) -> i32 {
    let numa_path = device_path.join("numa_node");
    fs::read_to_string(numa_path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(-1)
}

/// Check for NVSwitch presence.
fn check_nvswitch() -> bool {
    // Check for nvidia-fabricmanager or nvswitch devices
    let nvswitch_path = Path::new("/dev/nvidia-nvswitch0");
    if nvswitch_path.exists() {
        return true;
    }

    // Check in /sys
    let sys_path = Path::new("/sys/class/nvidia-nvswitch");
    if sys_path.exists() {
        return true;
    }

    false
}

/// Build NUMA node mapping for GPUs.
fn build_numa_mapping(gpus: &[GpuInfo]) -> Vec<i32> {
    gpus.iter()
        .map(|gpu| {
            let device_path = format!("/sys/bus/pci/devices/{}/numa_node", gpu.pcie_bus_id);
            fs::read_to_string(&device_path)
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(-1)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discover_topology() {
        // This test will pass even without GPUs
        let result = discover_topology();
        assert!(result.is_ok());
    }
}

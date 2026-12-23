//! Embedded dashboard assets.

use rust_embed::Embed;

/// Embedded dashboard files.
/// These are built from the dashboard/ directory (`npm run build`) and embedded
/// at compile time. The folder is relative to the workspace root.
///
/// `allow_missing` lets a fresh clone build without the Vue bundle: when
/// `dashboard/dist/` does not exist, nothing is embedded, `get` returns `None`
/// and the server falls back to [`fallback_dashboard_html`].
#[derive(Embed)]
#[folder = "$CARGO_MANIFEST_DIR/../../dashboard/dist/"]
#[allow_missing = true]
#[prefix = ""]
#[include = "*.html"]
#[include = "*.js"]
#[include = "*.css"]
#[include = "*.svg"]
#[include = "*.ico"]
#[include = "*.png"]
#[include = "*.woff"]
#[include = "*.woff2"]
pub struct DashboardAssets;

/// Fallback HTML dashboard for when the Vue.js build is not available.
/// This is used during development or if the dashboard hasn't been built.
pub fn fallback_dashboard_html(
    node_id: &str,
    is_leader: bool,
    agent_count: usize,
    tac_version: u64,
    ago_version: u64,
    fp8_version: u64,
) -> String {
    let leader_status = if is_leader { "Leader" } else { "Follower" };
    format!(
        r#"<!DOCTYPE html>
<html>
<head>
    <title>GPU-Aware Dashboard (Fallback)</title>
    <meta charset="utf-8">
    <meta http-equiv="refresh" content="5">
    <script src="https://cdn.tailwindcss.com"></script>
    <script>
        tailwind.config = {{
            theme: {{
                extend: {{
                    colors: {{
                        'gpu-dark': '#0f172a',
                        'gpu-card': '#1e293b',
                        'gpu-green': '#4ade80',
                        'gpu-blue': '#60a5fa',
                    }}
                }}
            }}
        }}
    </script>
</head>
<body class="bg-gpu-dark min-h-screen text-gray-100">
    <div class="max-w-6xl mx-auto px-4 py-8">
        <div class="flex items-center space-x-3 mb-8">
            <div class="w-12 h-12 bg-gradient-to-br from-gpu-green to-gpu-blue rounded-lg flex items-center justify-center">
                <svg class="w-7 h-7 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
                </svg>
            </div>
            <div>
                <h1 class="text-2xl font-bold">GPU-Aware Dashboard</h1>
                <p class="text-gray-400 text-sm">Fallback Mode - Build Vue.js dashboard for full experience</p>
            </div>
        </div>

        <div class="bg-gpu-card rounded-lg p-6 mb-6 border border-slate-700">
            <div class="flex items-center justify-between">
                <div>
                    <h2 class="text-xl font-bold">{node_id}</h2>
                    <p class="text-gray-400">Coordinator Node</p>
                </div>
                <div class="flex items-center space-x-4">
                    <span class="px-3 py-1 bg-green-900/50 text-gpu-green rounded-full text-sm border border-green-700">
                        {leader_status}
                    </span>
                </div>
            </div>
        </div>

        <div class="grid grid-cols-4 gap-4 mb-6">
            <div class="bg-gpu-card rounded-lg p-6 text-center border border-slate-700">
                <div class="text-4xl font-bold text-gpu-blue">{agent_count}</div>
                <div class="text-sm text-gray-400 uppercase tracking-wider mt-2">Agents</div>
            </div>
            <div class="bg-gpu-card rounded-lg p-6 text-center border border-slate-700">
                <div class="text-4xl font-bold text-gpu-green">{tac_version}</div>
                <div class="text-sm text-gray-400 uppercase tracking-wider mt-2">TAC Plan</div>
            </div>
            <div class="bg-gpu-card rounded-lg p-6 text-center border border-slate-700">
                <div class="text-4xl font-bold text-purple-400">{ago_version}</div>
                <div class="text-sm text-gray-400 uppercase tracking-wider mt-2">AGO Plan</div>
            </div>
            <div class="bg-gpu-card rounded-lg p-6 text-center border border-slate-700">
                <div class="text-4xl font-bold text-orange-400">{fp8_version}</div>
                <div class="text-sm text-gray-400 uppercase tracking-wider mt-2">FP8 Plan</div>
            </div>
        </div>

        <div class="bg-gpu-card rounded-lg p-6 border border-slate-700">
            <h3 class="text-lg font-semibold mb-4">Build Full Dashboard</h3>
            <p class="text-gray-400 mb-4">To enable the full Vue.js + Tailwind dashboard:</p>
            <pre class="bg-gpu-dark p-4 rounded-lg text-sm overflow-x-auto">
cd dashboard
npm install
npm run build
cd ..
cargo build --release</pre>
        </div>

        <div class="text-center text-gray-500 text-sm mt-8">
            Auto-refreshes every 5 seconds
        </div>
    </div>
</body>
</html>"#,
        node_id = node_id,
        leader_status = leader_status,
        agent_count = agent_count,
        tac_version = tac_version,
        ago_version = ago_version,
        fp8_version = fp8_version,
    )
}

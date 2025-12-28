<script setup>
defineProps({
  agents: {
    type: Array,
    default: () => []
  }
})

function formatTime(timestamp) {
  if (!timestamp) return 'N/A'
  return new Date(timestamp).toLocaleString()
}

function timeSince(timestamp) {
  if (!timestamp) return 'N/A'
  const seconds = Math.floor((Date.now() - timestamp) / 1000)
  if (seconds < 60) return `${seconds}s ago`
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`
  return `${Math.floor(seconds / 3600)}h ago`
}
</script>

<template>
  <div class="card">
    <div class="flex items-center justify-between mb-6">
      <h3 class="text-lg font-semibold text-white flex items-center">
        <svg class="w-5 h-5 mr-2 text-gpu-blue" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
        </svg>
        Connected Agents
      </h3>
      <span class="badge-blue">{{ agents.length }} agents</span>
    </div>

    <div v-if="agents.length === 0" class="text-center py-8 text-gray-500">
      <svg class="w-12 h-12 mx-auto mb-3 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9.172 16.172a4 4 0 015.656 0M9 10h.01M15 10h.01M12 12h.01M12 12h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
      </svg>
      <p>No agents connected</p>
      <p class="text-sm mt-1">Start an agent with <code class="bg-gpu-dark px-2 py-1 rounded">gpu-aware-agent run</code></p>
    </div>

    <div v-else class="space-y-3">
      <div
        v-for="agent in agents"
        :key="agent.node_id"
        class="bg-gpu-dark/50 rounded-lg p-4 border border-gpu-border/50 hover:border-gpu-blue/50 transition-colors"
      >
        <div class="flex items-center justify-between">
          <div class="flex items-center space-x-3">
            <div class="w-10 h-10 rounded-lg bg-gradient-to-br from-gpu-green/20 to-gpu-blue/20 flex items-center justify-center">
              <svg class="w-5 h-5 text-gpu-green" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 12h14M5 12a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v4a2 2 0 01-2 2M5 12a2 2 0 00-2 2v4a2 2 0 002 2h14a2 2 0 002-2v-4a2 2 0 00-2-2" />
              </svg>
            </div>
            <div>
              <p class="font-medium text-white">{{ agent.node_id }}</p>
              <p class="text-sm text-gray-400">{{ agent.hostname }}</p>
            </div>
          </div>
          <div class="text-right">
            <div class="flex items-center space-x-2">
              <span class="badge-green text-xs">
                <svg class="w-3 h-3 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
                </svg>
                {{ agent.gpu_count }} GPUs
              </span>
              <span v-if="agent.has_topology" class="badge-blue text-xs">
                Topology
              </span>
            </div>
            <p class="text-xs text-gray-500 mt-1">
              Heartbeat: {{ timeSince(agent.last_heartbeat) }}
            </p>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

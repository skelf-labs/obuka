<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import StatusCard from './components/StatusCard.vue'
import MetricCard from './components/MetricCard.vue'
import AgentList from './components/AgentList.vue'
import PlanList from './components/PlanList.vue'

const status = ref(null)
const agents = ref([])
const plans = ref([])
const error = ref(null)
const loading = ref(true)
const lastUpdate = ref(null)

let refreshInterval = null

async function fetchData() {
  try {
    const [statusRes, agentsRes, plansRes] = await Promise.all([
      fetch('/status'),
      fetch('/api/v1/agents'),
      fetch('/api/v1/plans')
    ])

    status.value = await statusRes.json()
    agents.value = await agentsRes.json()
    plans.value = await plansRes.json()
    lastUpdate.value = new Date()
    error.value = null
  } catch (e) {
    error.value = `Failed to fetch data: ${e.message}`
  } finally {
    loading.value = false
  }
}

async function triggerReplan() {
  try {
    await fetch('/api/v1/replan', { method: 'POST' })
    await fetchData()
  } catch (e) {
    error.value = `Failed to trigger replan: ${e.message}`
  }
}

onMounted(() => {
  fetchData()
  refreshInterval = setInterval(fetchData, 5000)
})

onUnmounted(() => {
  if (refreshInterval) {
    clearInterval(refreshInterval)
  }
})
</script>

<template>
  <div class="min-h-screen bg-gpu-dark">
    <!-- Header -->
    <header class="border-b border-gpu-border bg-gpu-card/50 backdrop-blur sticky top-0 z-10">
      <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
        <div class="flex items-center justify-between">
          <div class="flex items-center space-x-3">
            <div class="w-10 h-10 bg-gradient-to-br from-gpu-green to-gpu-blue rounded-lg flex items-center justify-center">
              <svg class="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
              </svg>
            </div>
            <div>
              <h1 class="text-xl font-bold text-white">GPU-Aware Dashboard</h1>
              <p class="text-sm text-gray-400">Training Optimization Coordinator</p>
            </div>
          </div>
          <div class="flex items-center space-x-4">
            <span v-if="lastUpdate" class="text-sm text-gray-400">
              Last update: {{ lastUpdate.toLocaleTimeString() }}
            </span>
            <button @click="fetchData" class="btn-primary">
              <svg class="w-4 h-4 inline mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
              </svg>
              Refresh
            </button>
          </div>
        </div>
      </div>
    </header>

    <!-- Main Content -->
    <main class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
      <!-- Error Alert -->
      <div v-if="error" class="mb-6 p-4 bg-red-900/50 border border-red-700 rounded-lg text-red-200">
        {{ error }}
      </div>

      <!-- Loading State -->
      <div v-if="loading" class="flex items-center justify-center py-20">
        <div class="animate-spin rounded-full h-12 w-12 border-4 border-gpu-blue border-t-transparent"></div>
      </div>

      <template v-else>
        <!-- Status Overview -->
        <StatusCard v-if="status" :status="status" class="mb-8" />

        <!-- Metrics Grid -->
        <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
          <MetricCard
            title="Connected Agents"
            :value="status?.connected_agents ?? 0"
            icon="users"
            color="blue"
          />
          <MetricCard
            title="TAC Plan Version"
            :value="status?.plan_versions?.tac ?? 0"
            icon="network"
            color="green"
          />
          <MetricCard
            title="AGO Plan Version"
            :value="status?.plan_versions?.ago ?? 0"
            icon="zap"
            color="purple"
          />
          <MetricCard
            title="FP8 Plan Version"
            :value="status?.plan_versions?.fp8 ?? 0"
            icon="cpu"
            color="orange"
          />
        </div>

        <!-- Two Column Layout -->
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-8">
          <!-- Agents Section -->
          <AgentList :agents="agents" />

          <!-- Plans Section -->
          <PlanList :plans="plans" @replan="triggerReplan" />
        </div>

        <!-- Quick Links -->
        <div class="mt-8 card">
          <h3 class="text-lg font-semibold text-white mb-4">API Endpoints</h3>
          <div class="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
            <a href="/healthz" target="_blank" class="text-gpu-blue hover:text-blue-400 text-sm">
              /healthz
            </a>
            <a href="/readyz" target="_blank" class="text-gpu-blue hover:text-blue-400 text-sm">
              /readyz
            </a>
            <a href="/status" target="_blank" class="text-gpu-blue hover:text-blue-400 text-sm">
              /status
            </a>
            <a href="/metrics" target="_blank" class="text-gpu-blue hover:text-blue-400 text-sm">
              /metrics
            </a>
            <a href="/api/v1/agents" target="_blank" class="text-gpu-blue hover:text-blue-400 text-sm">
              /api/v1/agents
            </a>
            <a href="/api/v1/plans" target="_blank" class="text-gpu-blue hover:text-blue-400 text-sm">
              /api/v1/plans
            </a>
          </div>
        </div>
      </template>
    </main>

    <!-- Footer -->
    <footer class="border-t border-gpu-border mt-12 py-6">
      <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 text-center text-gray-500 text-sm">
        GPU-Aware Training Coordinator &bull; Auto-refreshes every 5 seconds
      </div>
    </footer>
  </div>
</template>

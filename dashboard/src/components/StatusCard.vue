<script setup>
defineProps({
  status: {
    type: Object,
    required: true
  }
})
</script>

<template>
  <div class="card">
    <div class="flex items-center justify-between">
      <div class="flex items-center space-x-4">
        <div class="w-16 h-16 rounded-xl bg-gradient-to-br from-gpu-green/20 to-gpu-blue/20 border border-gpu-green/30 flex items-center justify-center">
          <svg class="w-8 h-8 text-gpu-green" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 12h14M5 12a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v4a2 2 0 01-2 2M5 12a2 2 0 00-2 2v4a2 2 0 002 2h14a2 2 0 002-2v-4a2 2 0 00-2-2m-2-4h.01M17 16h.01" />
          </svg>
        </div>
        <div>
          <h2 class="text-2xl font-bold text-white">{{ status.node_id }}</h2>
          <p class="text-gray-400">Coordinator Node</p>
        </div>
      </div>

      <div class="flex items-center space-x-6">
        <!-- State Badge -->
        <div class="text-center">
          <div class="badge-green mb-1">
            <span class="w-2 h-2 rounded-full bg-gpu-green mr-2 animate-pulse"></span>
            {{ status.state }}
          </div>
          <p class="text-xs text-gray-500">State</p>
        </div>

        <!-- Leader Status -->
        <div class="text-center">
          <div :class="status.is_leader ? 'badge-blue' : 'badge-orange'">
            <svg v-if="status.is_leader" class="w-4 h-4 mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 3v4M3 5h4M6 17v4m-2-2h4m5-16l2.286 6.857L21 12l-5.714 2.143L13 21l-2.286-6.857L5 12l5.714-2.143L13 3z" />
            </svg>
            {{ status.is_leader ? 'Leader' : 'Follower' }}
          </div>
          <p class="text-xs text-gray-500">Role</p>
        </div>

        <!-- Leader ID -->
        <div v-if="status.leader_id" class="text-center">
          <div class="text-white font-mono text-sm bg-gpu-dark px-3 py-1 rounded">
            {{ status.leader_id }}
          </div>
          <p class="text-xs text-gray-500">Leader ID</p>
        </div>
      </div>
    </div>
  </div>
</template>

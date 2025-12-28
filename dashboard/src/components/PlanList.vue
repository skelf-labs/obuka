<script setup>
const props = defineProps({
  plans: {
    type: Array,
    default: () => []
  }
})

const emit = defineEmits(['replan'])

const planInfo = {
  tac: {
    name: 'TAC',
    fullName: 'Topology-Aware Collectives',
    description: 'Optimized ring/tree construction for GPU communication',
    icon: 'M21 12a9 9 0 01-9 9m9-9a9 9 0 00-9-9m9 9H3m9 9a9 9 0 01-9-9m9 9c1.657 0 3-4.03 3-9s-1.343-9-3-9m0 18c-1.657 0-3-4.03-3-9s1.343-9 3-9m-9 9a9 9 0 019-9',
    color: 'green'
  },
  ago: {
    name: 'AGO',
    fullName: 'Async Gradient Overlap',
    description: 'Bucket sizing for compute/communication overlap',
    icon: 'M13 10V3L4 14h7v7l9-11h-7z',
    color: 'purple'
  },
  fp8: {
    name: 'FP8',
    fullName: '8-bit Floating Point',
    description: 'Precision management with dynamic scaling',
    icon: 'M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z',
    color: 'orange'
  }
}
</script>

<template>
  <div class="card">
    <div class="flex items-center justify-between mb-6">
      <h3 class="text-lg font-semibold text-white flex items-center">
        <svg class="w-5 h-5 mr-2 text-gpu-purple" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-3 7h3m-3 4h3m-6-4h.01M9 16h.01" />
        </svg>
        Active Plans
      </h3>
      <button @click="emit('replan')" class="btn-success text-sm">
        <svg class="w-4 h-4 inline mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
        </svg>
        Trigger Replan
      </button>
    </div>

    <div v-if="plans.length === 0" class="text-center py-8 text-gray-500">
      <svg class="w-12 h-12 mx-auto mb-3 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2" />
      </svg>
      <p>No active plans</p>
      <p class="text-sm mt-1">Submit topology to generate plans</p>
    </div>

    <div v-else class="space-y-3">
      <div
        v-for="plan in plans"
        :key="plan.plan_type"
        class="bg-gpu-dark/50 rounded-lg p-4 border border-gpu-border/50 hover:border-gpu-purple/50 transition-colors"
      >
        <div class="flex items-center justify-between">
          <div class="flex items-center space-x-3">
            <div :class="[
              'w-10 h-10 rounded-lg flex items-center justify-center',
              planInfo[plan.plan_type]?.color === 'green' ? 'bg-green-900/30' : '',
              planInfo[plan.plan_type]?.color === 'purple' ? 'bg-purple-900/30' : '',
              planInfo[plan.plan_type]?.color === 'orange' ? 'bg-orange-900/30' : ''
            ]">
              <svg :class="[
                'w-5 h-5',
                planInfo[plan.plan_type]?.color === 'green' ? 'text-gpu-green' : '',
                planInfo[plan.plan_type]?.color === 'purple' ? 'text-gpu-purple' : '',
                planInfo[plan.plan_type]?.color === 'orange' ? 'text-gpu-orange' : ''
              ]" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" :d="planInfo[plan.plan_type]?.icon" />
              </svg>
            </div>
            <div>
              <p class="font-medium text-white">
                {{ planInfo[plan.plan_type]?.name || plan.plan_type.toUpperCase() }}
                <span class="text-gray-400 font-normal text-sm ml-2">
                  {{ planInfo[plan.plan_type]?.fullName }}
                </span>
              </p>
              <p class="text-sm text-gray-400">{{ planInfo[plan.plan_type]?.description }}</p>
            </div>
          </div>
          <div class="text-right">
            <div class="text-2xl font-bold text-white">v{{ plan.version }}</div>
            <span v-if="plan.active" class="badge-green text-xs">Active</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Plan Type Links -->
    <div class="mt-6 pt-4 border-t border-gpu-border/50">
      <p class="text-sm text-gray-400 mb-3">View plan details:</p>
      <div class="flex flex-wrap gap-2">
        <a href="/api/v1/plans/tac" target="_blank" class="text-sm text-gpu-green hover:text-green-400">
          TAC Plan →
        </a>
        <a href="/api/v1/plans/ago" target="_blank" class="text-sm text-gpu-purple hover:text-purple-400">
          AGO Plan →
        </a>
        <a href="/api/v1/plans/fp8" target="_blank" class="text-sm text-gpu-orange hover:text-orange-400">
          FP8 Plan →
        </a>
      </div>
    </div>
  </div>
</template>

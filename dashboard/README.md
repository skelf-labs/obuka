# GPU-Aware Dashboard

Vue.js + Tailwind CSS dashboard for the GPU-Aware Training Coordinator.

## Development

```bash
# Install dependencies
npm install

# Start development server (proxies API to localhost:8080)
npm run dev
```

## Production Build

```bash
# Build for production
npm run build

# The coordinator embeds the built files from dist/
# Rebuild the coordinator to include updated dashboard:
cd ..
cargo build --release
```

## Features

- Real-time cluster status monitoring
- Connected agents list with GPU counts
- TAC/AGO/FP8 plan version tracking
- Manual replan trigger
- Auto-refresh every 5 seconds
- Dark theme optimized for monitoring

## API Endpoints Used

- `GET /status` - Cluster status
- `GET /api/v1/agents` - Connected agents
- `GET /api/v1/plans` - Active plans
- `POST /api/v1/replan` - Trigger replanning

## Accessing the Dashboard

Once the coordinator is running:

```bash
# Start coordinator
./target/release/gpu-aware-coordinator serve

# Open dashboard in browser
open http://localhost:8080/dashboard/
```

If the Vue.js dashboard hasn't been built, a fallback HTML dashboard
will be served automatically.

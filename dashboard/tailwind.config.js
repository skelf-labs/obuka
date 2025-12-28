/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{vue,js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'gpu-dark': '#0f172a',
        'gpu-card': '#1e293b',
        'gpu-border': '#334155',
        'gpu-green': '#4ade80',
        'gpu-blue': '#60a5fa',
        'gpu-purple': '#a78bfa',
        'gpu-orange': '#fb923c',
      }
    },
  },
  plugins: [],
}

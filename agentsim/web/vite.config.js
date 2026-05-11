import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const proxyRules = {
  '/api': {
    target: 'http://localhost:8001',
    changeOrigin: true,
    rewrite: (path) => path.replace(/^\/api/, '')
  }
}

const crossOriginHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
}

export default defineConfig({
  plugins: [react()],
  server: {
    headers: crossOriginHeaders,
    proxy: proxyRules,
  },
  preview: {
    headers: crossOriginHeaders,
    proxy: proxyRules,
  },
})

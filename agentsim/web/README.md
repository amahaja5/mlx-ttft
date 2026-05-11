# Web frontend

Install and run:

```bash
cd web
npm install
npm run dev
```

The React app expects the backend API at `/api/*`. When developing with Vite, configure a proxy in `vite.config.js` or run the FastAPI server on port 8001 and use a reverse proxy.

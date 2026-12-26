import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development, /api calls are passed on to FastAPI, so no CORS setup is needed.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:8000" } },
});

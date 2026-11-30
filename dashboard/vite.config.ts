import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run dev` serves the page on :5173 with live reload. Requests to /api are passed on
// to `supervise dashboard` on :8000, so the page uses the same /api URLs in development
// and when FastAPI serves the built page.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});

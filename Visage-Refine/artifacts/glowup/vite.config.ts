import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      tailwindcss(),
    ],

    resolve: {
      alias: {
        "@": path.resolve(__dirname, "src"),
        "@assets": path.resolve(__dirname, "public"),
      },
      dedupe: ["react", "react-dom"],
    },

    root: __dirname,

    build: {
      outDir: path.resolve(__dirname, "dist"),
      emptyOutDir: true,
      sourcemap: true,
      rollupOptions: {
        output: {
          manualChunks: {
            vendor: ["react", "react-dom"],
            routing: ["wouter"],
            charts: ["recharts"],
            ui: ["lucide-react"],
          },
        },
      },
    },

    server: {
      port: 5173,
      strictPort: false,
      host: "0.0.0.0",
      allowedHosts: true,
      fs: {
        strict: true,
        allow: [__dirname],
      },
    },

    preview: {
      port: 4173,
      host: "0.0.0.0",
      allowedHosts: true,
    },
  };
});

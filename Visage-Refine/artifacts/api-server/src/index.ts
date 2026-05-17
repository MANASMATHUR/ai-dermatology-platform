import app from "./app";
import { logger } from "./lib/logger";

const rawPort = process.env["PORT"];

if (!rawPort) {
  throw new Error("PORT environment variable is required but was not provided.");
}

const port = Number(rawPort);
if (Number.isNaN(port) || port <= 0) {
  throw new Error(`Invalid PORT value: "${rawPort}"`);
}

const requiredEnvVars = isProduction()
  ? ["PORT", "SESSION_SECRET", "DATABASE_URL", "ALLOWED_ORIGINS"]
  : ["PORT"];

function isProduction() {
  return process.env.NODE_ENV === "production";
}

for (const envVar of requiredEnvVars) {
  if (!process.env[envVar]) {
    logger.error({ envVar }, `Missing required environment variable: ${envVar}`);
    if (isProduction()) {
      process.exit(1);
    }
  }
}

if (isProduction()) {
  const secret = process.env.SESSION_SECRET ?? "";
  if (secret.length < 32) {
    logger.error("SESSION_SECRET must be at least 32 characters in production");
    process.exit(1);
  }
}

app.listen(port, (err) => {
  if (err) {
    logger.error({ err }, "Error listening on port");
    process.exit(1);
  }
  logger.info({ port, env: process.env.NODE_ENV ?? "development" }, "Server listening");
});

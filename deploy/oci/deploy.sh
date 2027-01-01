#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/mithra/voice-ai-be}"
IMAGE_URI="${1:-}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8000/health}"

cd "$APP_DIR"

PREV_IMAGE="$(docker inspect --format='{{.Config.Image}}' mithra-ai-be 2>/dev/null || true)"

if [[ -n "$IMAGE_URI" ]]; then
  export OCI_IMAGE="$IMAGE_URI"
  docker pull "$OCI_IMAGE"
else
  git fetch origin
  git pull --ff-only origin "${DEPLOY_BRANCH:-main}"
  docker compose build backend
fi

echo "Running Alembic migrations..."
docker compose run --rm --no-deps backend alembic upgrade head

echo "Starting updated backend container..."
docker compose up -d --remove-orphans backend

echo "Waiting for health check at $HEALTH_URL..."
for i in $(seq 1 18); do
  if curl -sf "$HEALTH_URL" >/dev/null; then
    echo "Deployment healthy!"
    docker image prune -f >/dev/null 2>&1 || true
    exit 0
  fi
  sleep 5
done

echo "Health check failed! Attempting rollback..."
if [[ -n "$PREV_IMAGE" ]]; then
  export OCI_IMAGE="$PREV_IMAGE"
  docker compose up -d --remove-orphans backend
fi
exit 1

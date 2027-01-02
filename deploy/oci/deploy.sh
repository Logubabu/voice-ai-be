#!/usr/bin/env bash
# Usage: deploy.sh <image>   (runs on the VM from /opt/mithra)
set -euo pipefail
cd "$(dirname "$0")"
NEW_IMAGE="${1:?image required}"
PREV_IMAGE="$(cat current-image 2>/dev/null || true)"

dc() { docker compose -f compose.yml "$@"; }

export IMAGE="$NEW_IMAGE"
dc pull backend
dc up -d --wait postgres

# Back up before migrating; keep the latest 7
mkdir -p backups
dc exec -T postgres pg_dump -U mithra -Fc mithra_ai > "backups/$(date +%Y%m%d-%H%M%S).dump"
ls -1t backups/*.dump | tail -n +8 | xargs -r rm --

dc run --rm --no-deps backend alembic upgrade head

if dc up -d --wait --wait-timeout 180 backend; then
  echo "$NEW_IMAGE" > current-image
  dc up -d caddy
  dc restart caddy
  docker image prune -af --filter "until=168h" >/dev/null
  echo "Deployed $NEW_IMAGE"
else
  dc logs --tail 80 backend
  if [[ -n "$PREV_IMAGE" ]]; then
    echo "Rolling back to $PREV_IMAGE (database migrations are NOT reverted)"
    IMAGE="$PREV_IMAGE" dc up -d --wait backend
  fi
  exit 1
fi

#!/usr/bin/env bash
# ============================================================
# 知析 ZhiXi v3.0 — 华为云 ECS 一键部署与平滑升级脚本 (T24.1 / T27.2)
#
# 用法示例（在华为云 ECS Linux 终端执行）：
#   1) 首次完整部署（裸 IP 或临时 sslip.io 自动 HTTPS）：
#      bash scripts/deploy_cloud.sh \
#        --branch feat/a-module1-base \
#        --site-address 60-205-202-111.sslip.io \
#        --install-systemd \
#        --seed-demo
#
#   2) 后续日常增量升级（不重灌演示库、不重复安装 systemd）：
#      bash scripts/deploy_cloud.sh --branch main
#
#   3) 仅更新后端（不重构建前端）：
#      bash scripts/deploy_cloud.sh --branch feat/a-module1-base --skip-frontend
# ============================================================

set -euo pipefail

APP_DIR="${ZHIXI_APP_DIR:-/opt/bilimind}"
BRANCH="main"
SITE_ADDRESS="${ZHIXI_SITE_ADDRESS:-}"
SKIP_FRONTEND=0
SEED_DEMO=0
INSTALL_SYSTEMD=0
SKIP_GIT_PULL=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --app-dir)
      APP_DIR="$2"; shift 2 ;;
    --branch)
      BRANCH="$2"; shift 2 ;;
    --site-address)
      SITE_ADDRESS="$2"; shift 2 ;;
    --skip-frontend)
      SKIP_FRONTEND=1; shift ;;
    --seed-demo)
      SEED_DEMO=1; shift ;;
    --install-systemd)
      INSTALL_SYSTEMD=1; shift ;;
    --skip-git-pull)
      SKIP_GIT_PULL=1; shift ;;
    -h|--help)
      sed -n '2,22p' "$0"
      exit 0 ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

log() {
  printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1"
}

if [ ! -d "$APP_DIR" ]; then
  echo "[ERROR] APP_DIR does not exist: $APP_DIR" >&2
  exit 1
fi

cd "$APP_DIR"
mkdir -p logs data data/frames data/chroma_db

# 1) 同步 Git 代码（显式 refspec，兼容 --single-branch 克隆）
if [ "$SKIP_GIT_PULL" -eq 0 ] && [ -d ".git" ]; then
  log "Step 1/7: Fetching and checking out branch '${BRANCH}'"
  git fetch origin "+refs/heads/${BRANCH}:refs/remotes/origin/${BRANCH}"
  git checkout -B "$BRANCH" "origin/${BRANCH}"
else
  log "Step 1/7: Skipped git pull"
fi

# 2) 确保 .env 存在且权限收敛
if [ ! -f ".env" ]; then
  if [ -f ".env.example" ]; then
    cp .env.example .env
    log "[WARN] Created .env from .env.example — 请立即填入真实华为云与大模型密钥"
  else
    touch .env
  fi
  chmod 600 .env
fi

# 若通过 --site-address 传入域名/sslip.io，自动写入或更新 .env 中的 ZHIXI_SITE_ADDRESS
if [ -n "$SITE_ADDRESS" ]; then
  if grep -q '^ZHIXI_SITE_ADDRESS=' .env 2>/dev/null; then
    sed -i "s|^ZHIXI_SITE_ADDRESS=.*|ZHIXI_SITE_ADDRESS=${SITE_ADDRESS}|" .env
  else
    printf '\nZHIXI_SITE_ADDRESS=%s\n' "$SITE_ADDRESS" >> .env
  fi
  case "$SITE_ADDRESS" in
    http://*|https://*)
      PUBLIC_URL="$SITE_ADDRESS" ;;
    :80)
      PUBLIC_URL="http://127.0.0.1:8000" ;;
    *)
      PUBLIC_URL="https://${SITE_ADDRESS}" ;;
  esac
  if grep -q '^ZHIXI_PUBLIC_URL=' .env 2>/dev/null; then
    sed -i "s|^ZHIXI_PUBLIC_URL=.*|ZHIXI_PUBLIC_URL=${PUBLIC_URL}|" .env
  else
    printf 'ZHIXI_PUBLIC_URL=%s\n' "$PUBLIC_URL" >> .env
  fi
fi

# 3) Python 虚拟环境与后端依赖
log "Step 2/7: Preparing Python venv & installing backend dependencies"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ ! -x ".venv/bin/python" ]; then
  "$PYTHON_BIN" -m venv .venv
fi
.venv/bin/pip install --upgrade pip >/dev/null
.venv/bin/pip install -r requirements.txt

# 4) 环境预检与幂等数据库迁移
log "Step 3/7: Running environment pre-check & idempotent DB migration"
.venv/bin/python scripts/check_env_ready.py || true
.venv/bin/python scripts/migrate_multimodal_segments.py

if [ "$SEED_DEMO" -eq 1 ]; then
  log "Step 3b: Seeding benchmark demo course into demo_session (idempotent)"
  .venv/bin/python scripts/load_benchmark_fixture.py --verify
  .venv/bin/python scripts/load_benchmark_fixture.py --seed
fi

# 5) 构建 Next.js 生产前端（可由 --skip-frontend 跳过）
if [ "$SKIP_FRONTEND" -eq 0 ] && [ -d "frontend" ]; then
  log "Step 4/7: Building Next.js production frontend"
  (
    cd frontend
    if [ -f "package-lock.json" ]; then
      npm ci --no-audit --no-fund
    else
      npm install --no-audit --no-fund
    fi
    npm run build
  )
else
  log "Step 4/7: Skipped frontend build"
fi

# 6) 安装/刷新 systemd 守护与定时巡检 + Caddy 配置
chmod +x scripts/healthcheck_cloud.sh scripts/deploy_cloud.sh

if [ "$INSTALL_SYSTEMD" -eq 1 ] && command -v systemctl >/dev/null 2>&1; then
  log "Step 5/7: Installing systemd units & 60s self-healing timer"
  for unit in zhixi-backend.service zhixi-frontend.service zhixi-healthcheck.service zhixi-healthcheck.timer; do
    sed "s|/opt/bilimind|${APP_DIR}|g" "scripts/systemd/${unit}" > "/etc/systemd/system/${unit}"
  done
  systemctl daemon-reload
  systemctl enable zhixi-backend.service zhixi-frontend.service zhixi-healthcheck.timer
  systemctl start zhixi-healthcheck.timer
else
  log "Step 5/7: Skipped systemd unit installation (pass --install-systemd on first setup)"
fi

if command -v caddy >/dev/null 2>&1; then
  log "Step 6/7: Syncing Caddyfile, fixing log permissions, and validating"
  touch "${APP_DIR}/logs/caddy-access.log"
  if id caddy >/dev/null 2>&1; then
    chown caddy:caddy "${APP_DIR}/logs/caddy-access.log" 2>/dev/null || true
    chmod 755 "${APP_DIR}" "${APP_DIR}/logs" 2>/dev/null || true
  fi
  if [ -d "/etc/caddy" ]; then
    sed "s|/opt/bilimind|${APP_DIR}|g" Caddyfile > /etc/caddy/Caddyfile
    ZHIXI_SITE_ADDRESS="${SITE_ADDRESS:-:80}" caddy validate --config /etc/caddy/Caddyfile
  fi
  if [ -n "$SITE_ADDRESS" ] && [ -d "/etc/systemd/system" ]; then
    mkdir -p /etc/systemd/system/caddy.service.d
    cat > /etc/systemd/system/caddy.service.d/zhixi-env.conf <<EOF
[Service]
Environment="ZHIXI_SITE_ADDRESS=${SITE_ADDRESS}"
EOF
    systemctl daemon-reload
  fi
fi

# 7) 重启前后端服务并做上线健康探活
log "Step 7/7: Restarting services and verifying health & capabilities"
if command -v systemctl >/dev/null 2>&1; then
  if systemctl list-unit-files | grep -q '^zhixi-backend\.service'; then
    systemctl restart zhixi-backend.service
  fi
  if [ "$SKIP_FRONTEND" -eq 0 ] && systemctl list-unit-files | grep -q '^zhixi-frontend\.service'; then
    systemctl restart zhixi-frontend.service
  fi
  if systemctl list-unit-files | grep -q '^caddy\.service'; then
    systemctl reload caddy.service || systemctl restart caddy.service
  fi
fi

sleep 3
curl -fsS http://127.0.0.1:8000/health && echo ""
curl -fsS http://127.0.0.1:8000/system/capabilities && echo ""
log "Deploy completed cleanly!"

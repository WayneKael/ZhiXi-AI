#!/usr/bin/env bash
# ============================================================
# 知析 ZhiXi v3.0 — 云端高可用健康巡检与崩溃自愈脚本 (T27.2)
#
# 建议通过 crontab 每分钟巡检一次：
#   * * * * * /opt/bilimind/scripts/healthcheck_cloud.sh
#
# 可通过环境变量覆盖默认配置：
#   ZHIXI_PUBLIC_URL=http://60.205.202.111   (配置域名后改为 https://你的域名)
#   ZHIXI_BACKEND_SERVICE=zhixi-backend
#   ZHIXI_FRONTEND_SERVICE=zhixi-frontend
#   ZHIXI_LOG_FILE=/opt/bilimind/logs/healthcheck.log
# ============================================================

set -u

PUBLIC_URL="${ZHIXI_PUBLIC_URL:-http://127.0.0.1:8000}"
FRONTEND_URL="${ZHIXI_FRONTEND_URL:-http://127.0.0.1:3000}"
BACKEND_SERVICE="${ZHIXI_BACKEND_SERVICE:-zhixi-backend}"
FRONTEND_SERVICE="${ZHIXI_FRONTEND_SERVICE:-zhixi-frontend}"
LOG_FILE="${ZHIXI_LOG_FILE:-/opt/bilimind/logs/healthcheck.log}"

mkdir -p "$(dirname "$LOG_FILE")" 2>/dev/null || true

log() {
  printf '%s | %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1" | tee -a "$LOG_FILE"
}

check_http_200() {
  local url="$1"
  local code
  code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 8 "$url" 2>/dev/null || echo '000')"
  [ "$code" = "200" ]
}

restart_service() {
  local svc="$1"
  if command -v systemctl >/dev/null 2>&1; then
    if systemctl list-unit-files | grep -q "^${svc}\.service"; then
      log "[RECOVER] Restarting systemd service: ${svc}"
      systemctl restart "$svc"
      return $?
    fi
  fi
  log "[WARN] Service ${svc} not managed by systemctl; please check process supervisor"
  return 1
}

# 1) 检查后端 /health 与 /system/capabilities
if ! check_http_200 "http://127.0.0.1:8000/health" || ! check_http_200 "http://127.0.0.1:8000/system/capabilities"; then
  log "[ALERT] Backend health or capabilities probe failed on localhost:8000"
  restart_service "$BACKEND_SERVICE"
  sleep 3
  if check_http_200 "http://127.0.0.1:8000/health"; then
    log "[OK] Backend recovered successfully"
  else
    log "[ERROR] Backend still unhealthy after restart"
  fi
fi

# 2) 检查前端页面可用性
if ! check_http_200 "$FRONTEND_URL"; then
  log "[ALERT] Frontend probe failed on ${FRONTEND_URL}"
  restart_service "$FRONTEND_SERVICE"
  sleep 3
  if check_http_200 "$FRONTEND_URL"; then
    log "[OK] Frontend recovered successfully"
  else
    log "[ERROR] Frontend still unhealthy after restart"
  fi
fi

# 3) 公网入口探测（若已设置外部 PUBLIC_URL）
if [ "$PUBLIC_URL" != "http://127.0.0.1:8000" ]; then
  if ! check_http_200 "${PUBLIC_URL%/}/api/proxy/health"; then
    log "[ALERT] Public entry probe failed: ${PUBLIC_URL%/}/api/proxy/health"
    if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files | grep -q "^caddy\.service"; then
      systemctl reload caddy || systemctl restart caddy
    fi
  fi
fi

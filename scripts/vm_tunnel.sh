#!/usr/bin/env bash
# GPU VM의 앱 서버(127.0.0.1:8000)를 임시 터널로 밖에 연다. VM 안에서 돌린다.
#   bash ~/suwon_chat/scripts/vm_tunnel.sh         Cloudflare 터널을 (다시) 열고 공개 주소를 찍는다
#   bash ~/suwon_chat/scripts/vm_tunnel.sh lhr     Cloudflare를 건너뛰고 localhost.run으로 연다
#   bash ~/suwon_chat/scripts/vm_tunnel.sh stop    터널을 모두 닫는다
# - Cloudflare 임시 터널(https://….trycloudflare.com): 열려 있는 동안 주소가 바뀌지 않는다. 다시 열면 바뀐다.
#   발급을 거절하면(429 등) 몇 번 다시 해 보고, 그래도 안 되면 localhost.run(https://….lhr.life)으로 연다.
#   localhost.run은 무료라 느리고, 열려 있는 동안에도 주소가 가끔 바뀐다.
# - 이미 열린 localhost.run 터널은 Cloudflare 터널이 열린 뒤에야 닫는다. 실패해도 지금 주소는 남는다.
# - 방화벽이나 외부 IP는 바꾸지 않는다. VM이 밖으로 나가는 연결만 쓴다. 접속 비밀번호(APP_PASSWORD)는 그대로 걸린다.
# - 앱 서버를 다시 띄워도(vm_restart.sh) 터널은 그대로다.  로그: ~/tunnel_cf.log, ~/tunnel_lhr.log
set -u
BIN="$HOME/bin/cloudflared"
CF_LOG="$HOME/tunnel_cf.log"
LR_LOG="$HOME/tunnel_lhr.log"
CF="[c]loudflared tunnel --no-autoupdate --url http://127.0.0.1:8000"
LR="[s]sh .*-R 80:127.0.0.1:8000 nokey@localhost.run"
CF_URL='https://[a-z0-9-]+\.trycloudflare\.com'
LR_URL='https://[a-z0-9.-]+\.lhr\.life'

if [ "${1:-}" = "stop" ]; then
  pkill -f "$CF" || true
  pkill -f "$LR" || true
  echo "터널을 모두 닫았다"
  exit 0
fi

# 로그에서 주소가 나오거나, 터널이 죽거나, 시간이 다 될 때까지 기다린다
wait_url() {   # $1: 로그, $2: 주소 모양, $3: 프로세스 번호
  for _ in $(seq 1 30); do
    url=$(grep -oE "$2" "$1" | tail -1)
    if [ -n "$url" ]; then
      echo "공개 주소: $url"
      return 0
    fi
    kill -0 "$3" 2>/dev/null || return 1
    sleep 1
  done
  return 1
}

open_lhr() {
  pkill -f "$LR" || true
  sleep 1
  setsid nohup ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
    -R 80:127.0.0.1:8000 nokey@localhost.run > "$LR_LOG" 2>&1 < /dev/null &
  wait_url "$LR_LOG" "$LR_URL" $! && return 0
  echo "localhost.run 주소를 받지 못했다. ~/tunnel_lhr.log 끝부분:" >&2
  tail -5 "$LR_LOG" >&2
  return 1
}

if [ "${1:-}" = "lhr" ]; then
  open_lhr
  exit $?
fi

if [ ! -x "$BIN" ]; then
  mkdir -p "$HOME/bin"
  curl -fsSL -o "$BIN" https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x "$BIN"
fi

if [ -x "$BIN" ]; then
  pkill -f "$CF" || true
  for wait in 0 20 40; do
    sleep "$wait"
    setsid nohup "$BIN" tunnel --no-autoupdate --url http://127.0.0.1:8000 > "$CF_LOG" 2>&1 < /dev/null &
    pid=$!
    if wait_url "$CF_LOG" "$CF_URL" "$pid"; then
      pkill -f "$LR" || true          # Cloudflare가 열렸으니 localhost.run은 닫는다
      exit 0
    fi
    pkill -f "$CF" || true
    echo "Cloudflare 터널을 받지 못했다: $(grep -m1 -oE 'failed.*' "$CF_LOG" || tail -1 "$CF_LOG")" >&2
  done
fi

if pgrep -f "$LR" >/dev/null; then
  echo "Cloudflare가 안 되어 지금 열린 localhost.run 터널을 그대로 둔다" >&2
  url=$(grep -oE "$LR_URL" "$LR_LOG" 2>/dev/null | tail -1)
  [ -n "$url" ] && echo "공개 주소: $url"
  exit 1
fi
echo "localhost.run으로 연다" >&2
open_lhr

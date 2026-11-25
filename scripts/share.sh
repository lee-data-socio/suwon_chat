#!/usr/bin/env bash
# 이 PC에서 서버를 띄우고 바깥에서 들어올 수 있는 공개 주소를 만든다 (Pinggy 무료 터널, 가입 없음).
#   scripts/share.sh            주소는 화면에 https://….pinggy-free.link 로 나온다
#   PORT=8010 scripts/share.sh  다른 포트로
# - PC가 켜져 있고 이 창이 열려 있는 동안만 접속된다. Ctrl+C로 끈다
# - 무료 터널은 60분마다 끊긴다. 그러면 새 주소로 다시 열고 새 주소를 보여 준다 (받는 사람에게 다시 알려야 한다)
# - 주소에 이 PC의 공인 IP가 들어간다
# (Cloudflare 터널·ngrok은 이 PC의 네트워크에서 막혀 있어 Pinggy를 쓴다. 2026-11-25 확인)
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8000}"
PYTHON="${PYTHON:-python}"

if [ ! -f frontend/dist/index.html ]; then
  (cd frontend && npm install && npm run build)
fi

if ! curl -sf "localhost:$PORT/api/chat/status" >/dev/null; then
  (cd backend && exec "$PYTHON" -m uvicorn suwon_chat.api:app --host 127.0.0.1 --port "$PORT") &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null' EXIT
  echo "서버를 켜는 중..."
  until curl -sf "localhost:$PORT/api/chat/status" >/dev/null; do sleep 1; done
fi

while true; do
  echo "공개 주소를 여는 중... 아래 https://….pinggy-free.link 주소를 보내면 된다"
  ssh -p 443 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
      -T -R0:localhost:"$PORT" a.pinggy.io || true
  echo "터널이 끊겼다 (무료는 60분). 5초 뒤 새 주소로 다시 연다. Ctrl+C로 끈다"
  sleep 5
done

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

# 접속 비밀번호. .env나 환경 변수에 APP_PASSWORD가 없으면 여기서 정한다 (받는 사람이 브라우저 로그인 창에 넣는 값)
if [ -z "${APP_PASSWORD:-}" ] && ! grep -qE '^APP_PASSWORD=.+' .env 2>/dev/null; then
  read -rsp "접속 비밀번호를 정하세요 (입력은 보이지 않는다. 비우면 누구나 들어온다): " APP_PASSWORD
  echo
  export APP_PASSWORD
fi

if curl -s -o /dev/null "localhost:$PORT/" 2>/dev/null; then
  echo "주의: $PORT 포트에 서버가 이미 떠 있어 그것을 쓴다. 비밀번호 설정을 바꿨다면 그 서버를 끄고 다시 실행한다"
else
  (cd backend && exec "$PYTHON" -m uvicorn suwon_chat.api:app --host 127.0.0.1 --port "$PORT") &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null' EXIT
  echo "서버를 켜는 중..."
  until curl -s -o /dev/null "localhost:$PORT/"; do sleep 1; done      # 비밀번호가 있으면 401이 오지만 켜진 것이다
fi

while true; do
  echo "공개 주소를 여는 중... 아래 https://….pinggy-free.link 주소를 보내면 된다"
  # Pinggy 무료 터널은 비밀번호를 묻는다(빈 값이면 된다). 묻는 줄이 서버 로그에 묻혀 멈춘 것처럼 보이므로 빈 값을 자동으로 넣는다
  SSH_ASKPASS="$(command -v true)" SSH_ASKPASS_REQUIRE=force \
  ssh -p 443 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
      -T -R0:localhost:"$PORT" a.pinggy.io < /dev/null || true
  echo "터널이 끊겼다 (무료는 60분). 5초 뒤 새 주소로 다시 연다. Ctrl+C로 끈다"
  sleep 5
done

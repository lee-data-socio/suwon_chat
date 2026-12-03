#!/usr/bin/env bash
# GPU VM 안에서 앱 서버를 다시 띄운다 (실시간 예측, 포트 8000). deploy_vm.sh가 부르고, VM에서 직접 돌려도 된다.
#   bash ~/suwon_chat/scripts/vm_restart.sh       로그: ~/server.log
# 내부망 주소(10.178.0.2)에서도 받는다: Cloud Run 중계(deploy_cloudrun_proxy.sh)가 VPC로 들어온다.
# 인터넷 쪽 방화벽은 8000을 열지 않으므로 밖에서 바로 들어올 수는 없다. 이 VM 안에서만 받으려면 HOST=127.0.0.1
PATTERN="[p]ython -m uvicorn suwon_chat.api:app"

# 옛 서버를 끄고, 정말 꺼질 때까지 기다린다 (GPU 메모리와 포트를 놓아야 새 서버가 뜬다)
pkill -f "$PATTERN" || true
for _ in $(seq 1 30); do
  pgrep -f "$PATTERN" >/dev/null || break
  sleep 1
done
pkill -9 -f "$PATTERN" || true
sleep 1

cd ~/suwon_chat/backend
PREDICT_BACKEND=live setsid nohup ~/venv/bin/python -m uvicorn suwon_chat.api:app --host "${HOST:-0.0.0.0}" --port 8000 \
  > ~/server.log 2>&1 < /dev/null &
PID=$!

# 모델을 올리는 데 시간이 걸린다. 새 프로세스가 살아 있고 포트가 HTTP로 답할 때 준비된 것으로 본다(401도 답이다)
for _ in $(seq 1 100); do
  if ! kill -0 "$PID" 2>/dev/null; then
    break
  fi
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8000/ || true)
  if [ -n "$code" ] && [ "$code" != "000" ]; then
    echo "서버 준비 완료 (pid $PID, HTTP $code)"
    exit 0
  fi
  sleep 3
done
echo "서버가 뜨지 않았다. ~/server.log 끝부분:" >&2
tail -20 ~/server.log >&2
exit 1

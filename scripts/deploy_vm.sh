#!/usr/bin/env bash
# 고친 코드를 GPU VM(실시간 예측)에 올리고 서버를 다시 띄운다. 1분 안팎 걸린다.
#   scripts/deploy_vm.sh
# - 화면을 다시 빌드하고, 백엔드 코드(backend/suwon_chat)와 빌드한 화면(frontend/dist)만 보낸다
#   (커밋하지 않은 변경도 들어간다). .env, 모델, 데이터는 VM에 있는 것을 그대로 쓴다
# - 22번 포트가 막힌 망에서도 되도록 IAP 터널로 접속한다
# - 서버는 VM의 8000번에 뜨고, 고정 주소(https://suwon-chat-….run.app, Cloud Run 중계)로 열린다. docs/DEPLOY.md 2절
# - 코드를 바꾸지 않았고 VM만 다시 켰다면 이 스크립트 대신 VM 안에서 bash ~/suwon_chat/scripts/vm_restart.sh 만 돌려도 된다
set -euo pipefail
cd "$(dirname "$0")/.."
VM="${VM:-suwon-demo}"
PROJECT="${PROJECT:-suwon-chat-515806}"
ZONE="${ZONE:-asia-northeast3-a}"
GCLOUD="${GCLOUD:-$(command -v gcloud || echo "$HOME/google-cloud-sdk/bin/gcloud")}"   # PATH에 없으면 홈에 받아 둔 것
where=(--project "$PROJECT" --zone "$ZONE" --tunnel-through-iap)

echo "화면을 빌드한다"
(cd frontend && npm run build >/dev/null)

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tar czf "$tmp/deploy.tgz" --exclude=__pycache__ backend/suwon_chat frontend/dist scripts/vm_restart.sh

echo "VM($VM)에 올린다"
"$GCLOUD" compute scp "$tmp/deploy.tgz" "$VM:~/deploy.tgz" "${where[@]}"
# 서버를 끄고 켜는 일은 VM 안의 스크립트가 한다. 이 명령줄에 서버 프로세스 이름을 넣으면 pkill이 이 접속까지 끊는다
"$GCLOUD" compute ssh "$VM" "${where[@]}" \
  --command 'cd ~/suwon_chat && rm -rf frontend/dist && tar xzf ~/deploy.tgz && bash scripts/vm_restart.sh'

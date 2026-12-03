#!/usr/bin/env bash
# Cloud Run을 GPU VM 앞의 중계로만 쓴다. 고정 주소(https://suwon-chat-….run.app)로 들어온 요청을
# 구글 내부망(Direct VPC egress)으로 VM 앱(10.178.0.2:8000)에 넘긴다. 예측은 VM의 L4 GPU가 실시간으로 한다.
#   scripts/deploy_cloudrun_proxy.sh            처음이든 다시든 같은 명령. 같은 주소에 덮어쓴다
# - Cloud Run에는 공식 Caddy 이미지만 올린다(빌드 없음). 앱 코드·API 키는 VM에만 있다.
# - VM은 인터넷에 직접 열리지 않는다. VM 앱은 내부망에서도 받고(vm_restart.sh, 0.0.0.0:8000),
#   기본 방화벽 default-allow-internal(10.128.0.0/9)이 Cloud Run이 쓰는 서브넷(10.178.0.0/20)에서 오는 연결을 허용한다.
# - 접속 비밀번호(APP_PASSWORD)는 VM 앱이 그대로 묻는다. 답변 스트리밍(SSE)은 바로바로 넘긴다(flush_interval -1).
# - VM을 끄면 주소는 살아 있어도 502가 난다. 예전처럼 앱 전체를 Cloud Run에 올리던 deploy_cloudrun.sh를 다시 돌리면
#   이 중계를 덮어쓰므로 주의한다.
set -euo pipefail
PROJECT="${PROJECT:-suwon-chat-515806}"
REGION="${REGION:-asia-northeast3}"
SERVICE="${SERVICE:-suwon-chat}"
VM_ADDR="${VM_ADDR:-10.178.0.2:8000}"
GCLOUD="${GCLOUD:-$(command -v gcloud || echo "$HOME/google-cloud-sdk/bin/gcloud")}"

envfile=$(mktemp)
trap 'rm -f "$envfile"' EXIT
cat > "$envfile" <<EOF
CADDYFILE: |
  {
  	admin off
  	auto_https off
  	servers {
  		trusted_proxies static 0.0.0.0/0
  	}
  }
  :8080 {
  	reverse_proxy ${VM_ADDR} {
  		flush_interval -1
  	}
  }
EOF

# 환경 변수는 이 파일의 것으로 모두 바꾼다 (예전 앱 배포가 넣어 둔 API 키 등은 지워진다)
"$GCLOUD" run deploy "$SERVICE" \
  --project "$PROJECT" --region "$REGION" \
  --image docker.io/library/caddy:2-alpine \
  --command sh \
  --args='^|^-c|printf "%s" "$CADDYFILE" > /tmp/Caddyfile && exec caddy run --config /tmp/Caddyfile --adapter caddyfile' \
  --env-vars-file "$envfile" \
  --port 8080 --cpu 1 --memory 512Mi \
  --min-instances 0 --max-instances 2 --concurrency 80 --timeout 3600 \
  --network default --subnet default --vpc-egress private-ranges-only \
  --allow-unauthenticated --quiet

"$GCLOUD" run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format='value(status.url)'

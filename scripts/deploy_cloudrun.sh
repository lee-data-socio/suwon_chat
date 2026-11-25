#!/usr/bin/env bash
# Google Cloud Run에 올린다. 내 PC를 꺼도 고정 주소(https://….run.app)로 열린다.
#   scripts/deploy_cloudrun.sh 프로젝트ID        처음이든 고친 뒤든 같은 명령. 같은 주소에 덮어쓴다
# 먼저 한 번: gcloud auth login
# - .env의 ANTHROPIC_API_KEY · APP_PASSWORD · CHAT_MODEL을 서비스의 환경 변수로 넣는다 (.env 파일 자체는 올리지 않는다)
# - 지금 폴더의 파일을 올린다 (커밋하지 않은 변경도 들어간다). 빼는 것은 .gcloudignore
# - 서버는 하나만 둔다 (대화 기록이 서버 메모리에 있으므로). 아무도 안 쓰면 꺼지고, 다음 접속 때 20~30초 걸려 켜진다
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT="${1:?프로젝트 ID를 준다: scripts/deploy_cloudrun.sh 프로젝트ID}"
REGION="${REGION:-asia-northeast3}"        # 서울
SERVICE="${SERVICE:-suwon-chat}"
GCLOUD="${GCLOUD:-$(command -v gcloud || echo "$HOME/google-cloud-sdk/bin/gcloud")}"   # PATH에 없으면 홈에 받아 둔 것

# .env의 값 (서버처럼 처음 나온 값). 환경 변수가 있으면 그것이 먼저다
env_value() {
  grep -E "^[[:space:]]*(export[[:space:]]+)?$1=" .env 2>/dev/null | head -1 | cut -d= -f2- \
    | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e "s/^[\"']//" -e "s/[\"']\$//"
}
KEY="${ANTHROPIC_API_KEY:-$(env_value ANTHROPIC_API_KEY)}"
PW="${APP_PASSWORD:-$(env_value APP_PASSWORD)}"
MODEL="${CHAT_MODEL:-$(env_value CHAT_MODEL)}"
[ -n "$KEY" ] || { echo "ANTHROPIC_API_KEY가 .env에 없다"; exit 1; }
[ -n "$PW" ] || echo "주의: APP_PASSWORD가 비어 있다. 주소를 아는 누구나 들어온다"

# 키가 명령줄(프로세스 목록)에 드러나지 않게 파일로 넘기고 끝나면 지운다
VARS="$(mktemp)"
trap 'rm -f "$VARS"' EXIT
yaml() { printf "%s: '%s'\n" "$1" "$(printf '%s' "$2" | sed "s/'/''/g")"; }
{ yaml ANTHROPIC_API_KEY "$KEY"; yaml APP_PASSWORD "$PW"; [ -z "$MODEL" ] || yaml CHAT_MODEL "$MODEL"; } > "$VARS"

echo "필요한 서비스를 켠다 (처음에만 1~2분)"
"$GCLOUD" services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project "$PROJECT"

echo "올린다. Google 쪽에서 이미지를 만들고 띄운다 (처음 10분쯤, 다음부터 3~5분)"
"$GCLOUD" run deploy "$SERVICE" --project "$PROJECT" --region "$REGION" --source . \
  --memory 2Gi --cpu 1 --cpu-boost --max-instances 1 --min-instances 0 --timeout 600 \
  --allow-unauthenticated --env-vars-file "$VARS" --quiet

URL="$("$GCLOUD" run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')"
echo
echo "주소: $URL"
[ -z "$PW" ] || echo "들어갈 때 비밀번호는 .env의 APP_PASSWORD (이름은 아무것이나)"

# 웹 배포·실행 방법

## 1. 접속 (받는 사람)

- 주소: https://suwon-chat-994006710753.asia-northeast3.run.app
- 로그인 창이 뜨면 **이름은 아무거나**, **비밀번호**는 공유받은 값을 넣는다.
- 한동안 아무도 안 쓰면 서버가 꺼진다. 처음 열 때 20~30초 걸릴 수 있다. 시연 직전에 한 번 열어 둔다.

## 2. 다시 올리기 (코드·비밀번호·키를 바꾼 뒤)

```bash
cd ~/my_project/suwon_chat
scripts/deploy_cloudrun.sh suwon-chat-515806
```

- 3~5분 걸린다. 주소는 그대로다.
- `.env`의 값이 서버로 들어간다.

| `.env` 항목 | 뜻 |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API 키 |
| `APP_PASSWORD` | 접속 비밀번호 (비우면 누구나 들어온다) |
| `CHAT_MODEL` | 대화 모델 (`claude-haiku-5-5`가 가장 싸다) |

- `.env` 파일 자체는 올라가지 않는다. 지금 폴더의 파일이 올라가므로 커밋하지 않은 변경도 들어간다.
- 로그인이 풀렸다고 나오면 먼저 다시 로그인한다: `~/google-cloud-sdk/bin/gcloud auth login --no-launch-browser`

## 3. 알아 둘 점

- **요금**: 질문마다 Claude 요금이 `.env`의 키로 나간다. Cloud Run은 적게 쓰면 무료 범위다. 콘솔 → 결제 → **예산 및 알림**에서 예산을 걸어 둔다.
- **대화 기록**: 브라우저마다 따로 보인다. 서버가 꺼졌다 켜지면 지워진다.
- **할 수 없는 것**: "30대 여성"처럼 두 속성을 겹친 집단은 예측하지 않는다 (학습·정답 자료가 속성 하나씩뿐이다).

## 4. 내 PC에서 임시로 공유 (클라우드 없이)

```bash
cd ~/my_project/suwon_chat
conda activate llm
scripts/share.sh
```

- 화면에 나오는 `https://….pinggy-free.link` 주소를 보낸다. 비밀번호는 위와 같다.
- PC와 그 터미널 창이 켜져 있는 동안만 열린다. **60분마다 주소가 바뀐다.** 끌 때는 `Ctrl+C`.

## 5. 문제가 생기면

| 증상 | 할 일 |
|---|---|
| 주소가 아예 안 열린다 | 30초 기다린 뒤 새로고침 (서버가 켜지는 중) |
| 비밀번호가 안 맞는다 | `.env`의 `APP_PASSWORD` 확인. 바꿨다면 2번으로 다시 올렸는지 확인 |
| 추천 질문이 "저장된 답변"으로 나오고 직접 한 질문은 답이 안 나온다 | API 키가 틀렸거나 Anthropic 사용 한도에 닿았다. 키 확인 후 다시 올린다 |
| 배포가 권한 오류로 실패 | README의 "웹에 올리기 (Google Cloud Run)" 절의 권한 명령을 실행한다 |
| 서버 기록을 보고 싶다 | `~/google-cloud-sdk/bin/gcloud run services logs read suwon-chat --project suwon-chat-515806 --region asia-northeast3 --limit 50` |

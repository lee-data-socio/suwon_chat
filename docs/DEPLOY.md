# 웹 배포·실행 방법

## 1. 접속 (받는 사람)

- 주소: https://suwon-chat-64pf6m6n3a-du.a.run.app (같은 서비스: https://suwon-chat-994006710753.asia-northeast3.run.app)
- 로그인 창이 뜨면 **이름은 아무거나**, **비밀번호**는 공유받은 값을 넣는다.
- 주소는 Cloud Run이지만, 예측은 GPU VM(`suwon-demo`, L4)이 실시간으로 한다. **VM이 꺼져 있으면 502가 난다.** 시연 전에 VM을 켜고 한 번 열어 둔다.

## 1-1. 시연 전에 VM 켜고 앱 띄우기 (브라우저만으로)

VM을 켜도 앱은 저절로 뜨지 않는다. 아래를 한 번 한다. 다른 PC에서도 구글 계정으로 콘솔에 들어가면 된다.

1. https://console.cloud.google.com → 위쪽에서 프로젝트 `suwon-chat-515806` 선택 → **Compute Engine → VM 인스턴스**
2. `suwon-demo` 줄의 **⋮ → 시작/재개**. 상태가 초록 체크가 될 때까지 1분쯤 기다린다.
   - GPU가 모자라 시작이 거절되면(`ZONE_RESOURCE_POOL_EXHAUSTED` 등) 몇 분 뒤 다시 누른다.
3. 같은 줄의 **SSH** 버튼 → 브라우저 터미널 창이 열리면 아래 한 줄을 붙여 넣는다.
   ```bash
   sudo -iu uos bash /home/uos/suwon_chat/scripts/vm_restart.sh
   ```
   - 브라우저 SSH는 다른 사용자 이름으로 들어가므로, 앱을 설치한 사용자(`uos`)로 바꿔 실행한다(`sudo -iu uos`).
   - 모델을 GPU에 올리느라 1~2분 걸린다. `서버 준비 완료 (pid …, HTTP 401)`이 나오면 된 것이다(401은 비밀번호를 묻는다는 뜻).
4. 위 1절의 주소를 열어 로그인해 본다. SSH 창은 닫아도 앱은 계속 돈다.
5. 시연이 끝나면 **⋮ → 중지**. 켜져 있는 동안 시간당 약 $1이 나간다.

- 주소가 계속 502를 내면, VM 인스턴스 목록의 **내부 IP**가 `10.178.0.2`인지 본다. 다르면 내 PC에서 `VM_ADDR=<새 내부 IP>:8000 scripts/deploy_cloudrun_proxy.sh`로 중계를 다시 올린다.
- 코드를 고쳐 다시 올릴 때는 이 절차 대신 내 PC에서 `scripts/deploy_vm.sh`를 돌린다(VM은 켜져 있어야 한다).

## 2. 구조와 다시 올리기

```
사용자 → https://suwon-chat-….run.app (Cloud Run: Caddy 중계만) → 구글 내부망(VPC) → VM 10.178.0.2:8000 (앱 + L4 GPU)
```

- **앱 코드·저장된 답변을 바꾼 뒤**: VM에 올린다. 주소는 그대로다.
  ```bash
  scripts/deploy_vm.sh          # 프론트 빌드 → VM에 복사 → 앱 다시 띄우기 (scripts/vm_restart.sh)
  ```
- **중계를 처음 만들거나 고칠 때만**: `scripts/deploy_cloudrun_proxy.sh` (공식 Caddy 이미지, 빌드 없음, 1~2분)
- VM은 인터넷에 직접 열리지 않는다. 앱은 `0.0.0.0:8000`에서 받지만 인터넷 쪽 방화벽은 8000을 열지 않고,
  Cloud Run은 기본 규칙 `default-allow-internal`(10.128.0.0/9)로 내부망을 통해 들어온다.
- API 키(`ANTHROPIC_API_KEY`), 비밀번호(`APP_PASSWORD`), 대화 모델(`CHAT_MODEL`)은 **VM의 `~/suwon_chat/.env`** 에 있다. 바꾼 뒤 `scripts/vm_restart.sh`로 다시 띄운다.
- 예전처럼 앱 전체를 GPU 없이 Cloud Run에 올리는 `scripts/deploy_cloudrun.sh`를 돌리면 이 중계를 **덮어쓴다**(예측이 미리 계산한 값으로 바뀐다). 되돌리려면 `deploy_cloudrun_proxy.sh`를 다시 돌린다.
- 로그인이 풀렸다고 나오면 먼저 다시 로그인한다: `~/google-cloud-sdk/bin/gcloud auth login --no-launch-browser`

## 3. 알아 둘 점

- **요금**: 질문마다 Claude 요금이 `.env`의 키로 나간다. GPU VM은 켜져 있는 동안 시간당 약 $1이 나간다(끌 때는 콘솔에서 중지). Cloud Run 중계는 적게 쓰면 무료 범위다. 콘솔 → 결제 → **예산 및 알림**에서 예산을 걸어 둔다.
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

## 4-1. (예비) GPU VM을 임시 터널로 열기

위 Cloud Run 주소를 쓸 수 없을 때만 쓴다. 주소가 바뀐다.

VM 안에서 Cloudflare 임시 터널을 연다. Cloudflare가 발급을 거절하면(429) 몇 번 다시 해 보고, 그래도 안 되면 localhost.run(`https://….lhr.life`)으로 연다. 방화벽이나 외부 IP는 바꾸지 않는다.

```bash
G=~/google-cloud-sdk/bin/gcloud; O="--zone asia-northeast3-a --tunnel-through-iap --project suwon-chat-515806"
$G compute scp $O scripts/vm_tunnel.sh suwon-demo:~/suwon_chat/scripts/     # 처음 한 번 (스크립트를 고쳤을 때도)
$G compute ssh suwon-demo $O --command "bash ~/suwon_chat/scripts/vm_tunnel.sh"        # 열기 → 공개 주소: https://….trycloudflare.com (또는 ….lhr.life)
$G compute ssh suwon-demo $O --command "bash ~/suwon_chat/scripts/vm_tunnel.sh lhr"    # Cloudflare 없이 localhost.run으로 바로
$G compute ssh suwon-demo $O --command "bash ~/suwon_chat/scripts/vm_tunnel.sh stop"   # 닫기
```

- 비밀번호는 위와 같다(`APP_PASSWORD`). 주소와 비밀번호를 아는 사람은 누구나 질문할 수 있고, 질문마다 Claude 요금이 나간다.
  필요하면 VM의 `.env`에 `CHAT_LIMIT_PER_MIN`(한 사람의 분당 질문 수)을 넣고 `scripts/vm_restart.sh`로 다시 띄운다.
- 주소는 터널을 다시 열 때마다 바뀐다. 앱 서버를 다시 띄워도 터널은 그대로이고, VM을 껐다 켜면 다시 연다.

## 5. 문제가 생기면

| 증상 | 할 일 |
|---|---|
| 주소가 502를 낸다 | GPU VM이 꺼졌거나 앱이 안 떠 있다. 콘솔에서 VM을 켠 뒤 `scripts/deploy_vm.sh`(또는 VM에서 `bash ~/suwon_chat/scripts/vm_restart.sh`) |
| 주소가 아예 안 열린다 | 몇 초 기다린 뒤 새로고침 (중계가 켜지는 중) |
| 비밀번호가 안 맞는다 | VM의 `~/suwon_chat/.env`의 `APP_PASSWORD` 확인. 바꿨다면 `vm_restart.sh`로 다시 띄웠는지 확인 |
| 추천 질문이 "저장된 답변"으로 나오고 직접 한 질문은 답이 안 나온다 | API 키가 틀렸거나 Anthropic 사용 한도에 닿았다. 키 확인 후 다시 올린다 |
| 배포가 권한 오류로 실패 | README의 "웹에 올리기 (Google Cloud Run)" 절의 권한 명령을 실행한다 |
| 서버 기록을 보고 싶다 | 앱: VM의 `~/server.log`. 중계: `~/google-cloud-sdk/bin/gcloud run services logs read suwon-chat --project suwon-chat-515806 --region asia-northeast3 --limit 50` |

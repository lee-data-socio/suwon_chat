---
title: Suwon Survey Chat
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: 수원서베이 응답 예측 시연 챗봇
---

# 수원서베이 응답 예측 챗봇 (시연용)

수원서베이로 학습한 언어 모델이 집단별 응답 분포를 어떻게 예측했는지 채팅으로 보여 주는 시연 화면이다.
예측은 연구실 GPU 서버에서 미리 계산해 둔 값을 쓴다.

- 답변 문장은 Claude API가 쓴다. Space의 **Settings → Variables and secrets**에 `ANTHROPIC_API_KEY`를 Secret으로 넣는다.
  넣지 않으면 추천 질문만 저장된 답변으로 나온다.
- 대화 기록은 서버 메모리에만, 브라우저마다 따로 둔다. Space가 다시 켜지면 사라진다.

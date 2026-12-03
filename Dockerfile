# 수원서베이 시연 챗봇을 컨테이너 하나로 띄운다 (Hugging Face Spaces의 Docker Space용, 다른 곳에서도 돈다)
#   docker build -t suwon-chat . && docker run -p 7860:7860 -e ANTHROPIC_API_KEY=... suwon-chat
# 예측은 저장된 값(lookup)만 쓴다. GPU·8B 모델·어댑터는 들어가지 않는다.

# ---- 1. 화면 빌드 ----------------------------------------------------------------
FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- 2. 앱 서버 ------------------------------------------------------------------
FROM python:3.12-slim
# 무료 CPU Space는 2코어다. torch가 호스트의 코어 수만큼 스레드를 띄우지 않게 한다
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf \
    PREDICT_BACKEND=lookup
WORKDIR /app

# torch는 CPU판을 깐다 (CUDA판보다 훨씬 작다). 나머지는 requirements.txt와 같은 판
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install fastapi==0.162.4 uvicorn==0.54.0 pydantic==2.14.3 numpy==2.5.4 anthropic==2.8.0 langchain-core==1.8.5 langchain-anthropic==1.7.13 transformers==5.22.2

# 문항·참고 문서 검색에 쓰는 임베딩 모델을 이미지에 넣는다. 색인(data/*_vectors.npy)을 만든 판과 같은 판이다.
# 서버는 이것을 오프라인으로 읽기만 한다 (reports.LocalEmbedder는 local_files_only)
# 판을 해시로 받으면 refs/main이 생기지 않아 오프라인에서 못 찾는다. 받은 판을 main으로 가리킨다
RUN python -c "import pathlib; from huggingface_hub import snapshot_download; rev = '614241f622f53c4eeff9890bdc4f31cfecc418b3'; snap = pathlib.Path(snapshot_download('intfloat/multilingual-e5-small', revision=rev, allow_patterns=['config.json', 'model.safetensors', 'sentencepiece.bpe.model', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json'])); refs = snap.parents[1] / 'refs'; refs.mkdir(exist_ok=True); (refs / 'main').write_text(rev)" \
 && chmod -R a+rwX /app/.hf
ENV HF_HUB_OFFLINE=1

COPY backend/suwon_chat backend/suwon_chat
COPY data data
COPY reports reports
COPY concepts concepts
COPY --from=web /web/dist frontend/dist

# Spaces는 컨테이너를 uid 1000으로 돌린다
USER 1000
WORKDIR /app/backend
EXPOSE 7860
CMD ["sh", "-c", "exec python -m uvicorn suwon_chat.api:app --host 0.0.0.0 --port ${PORT:-7860}"]

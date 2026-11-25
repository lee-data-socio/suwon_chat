"""경로와 설정값. 모델 이름 같은 값은 코드에 박지 않고 환경 변수로 받는다."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """`.env`의 KEY=VALUE를 환경 변수로 올린다. 이미 설정된 값은 건드리지 않는다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


_load_dotenv(ROOT / ".env")

# 원본 자료. 정리본 폴더가 있으면 그것을, 없으면 저장소에 든 묶음(source_data/, 필요한 파일만 고른 것)을 읽는다
_FULL_SOURCE = ROOT / "수원서베이_학습결과_정리본"
SOURCE_DIR = Path(os.environ.get("SUWON_SOURCE_DIR", _FULL_SOURCE if _FULL_SOURCE.exists() else ROOT / "source_data"))
DB_PATH = Path(os.environ.get("SUWON_DB_PATH", ROOT / "data" / "suwon.db"))
FRONTEND_DIST = ROOT / "frontend" / "dist"

# 참고 문서(보고서)와 그 색인
REPORTS_DIR = Path(os.environ.get("SUWON_REPORTS_DIR", ROOT / "reports"))
REPORTS_INDEX = DB_PATH.parent / "reports_index.json"
REPORTS_VECTORS = DB_PATH.parent / "reports_vectors.npy"
# 개념 사전과 문항 검색 색인. 담당자의 일상어 질문을 맞는 문항에 잇는다 (suwon_chat/concepts.py)
CONCEPTS_FILE = Path(os.environ.get("SUWON_CONCEPTS_FILE", ROOT / "concepts" / "개념사전.md"))
CONCEPTS_INDEX = DB_PATH.parent / "concepts_index.json"
CONCEPTS_VECTORS = DB_PATH.parent / "concepts_vectors.npy"
# 서버를 켤 때 임베딩 모델을 미리 올릴지. 꺼도 첫 검색 때 올라간다.
WARM_EMBEDDER = os.environ.get("SUWON_WARM_EMBEDDER", "1") != "0"

# 예측을 어디서 가져올지
#   lookup: 정리본에 저장된 예측을 조회한다 (기본. GPU 필요 없음)
#   live:   GPU에서 Bllossom 8B를 직접 돌린다 (suwon_chat/live.py)
#   gguf:   GPU 없이 양자화한 Bllossom 8B를 CPU에서 돌린다 (suwon_chat/quantized.py)
PREDICT_BACKEND = os.environ.get("PREDICT_BACKEND", "lookup").strip().lower()
DEFAULT_BASE_MODEL = "MLP-KTLim/llama-3-Korean-Bllossom-8B"
LIVE_BASE_MODEL = os.environ.get("LIVE_BASE_MODEL", DEFAULT_BASE_MODEL)   # 허깅페이스 이름이나 로컬 폴더
# 허깅페이스에서 받을 판. 2026-11-15에 확인한 가중치이고, 2024-06-19 이후로 가중치 파일이 바뀌지 않았다
LIVE_BASE_REVISION = os.environ.get("LIVE_BASE_REVISION", "ed9647c18477ee09a03690c613c859eddca24362")
ADAPTER_DIR = Path(os.environ.get("SUWON_ADAPTER_DIR", ROOT / "adapters"))                    # exp1, exp2, exp3 폴더가 든 곳
LIVE_DEVICE = os.environ.get("LIVE_DEVICE", "").strip().lower()   # cuda | mps | xpu | cpu. 비우면 알아서 고른다
LIVE_DTYPE = os.environ.get("LIVE_DTYPE", "").strip().lower()     # bfloat16 | float16 | float32. 비우면 bfloat16
LIVE_4BIT = os.environ.get("LIVE_4BIT", "0") == "1"               # 4비트로 줄여 올린다 (NVIDIA GPU)
_batch = os.environ.get("LIVE_BATCH", "").strip()
LIVE_BATCH = int(_batch) if _batch.isdigit() else 0               # 한 번에 돌릴 프롬프트 수. 0이면 GPU 8, 그 밖은 1

# 양자화 모델 (PREDICT_BACKEND=gguf). Bllossom 팀이 올린 4비트 파일이 기본이다
GGUF_REPO = os.environ.get("GGUF_REPO", "MLP-KTLim/llama-3-Korean-Bllossom-8B-gguf-Q4_K_M")
GGUF_FILE = os.environ.get("GGUF_FILE", "llama-3-Korean-Bllossom-8B-Q4_K_M.gguf")
GGUF_MODEL = Path(os.environ.get("GGUF_MODEL", ROOT / "models" / GGUF_FILE))     # 받아 둔 파일의 경로
_threads = os.environ.get("GGUF_THREADS", "").strip()
GGUF_THREADS = int(_threads) if _threads.isdigit() else 0                        # 0이면 CPU 코어의 절반

# 접속 비밀번호. 정하면 화면과 API 모두 이 비밀번호를 넣어야 열린다 (브라우저 로그인 창). 비우면 누구나 들어온다
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")

CHAT_MODEL = os.environ.get("CHAT_MODEL", "claude-haiku-5-5")
CHAT_EFFORT = os.environ.get("CHAT_EFFORT", "low")
CHAT_MAX_TOKENS = int(os.environ.get("CHAT_MAX_TOKENS", "8000"))
# 1분에 받는 대화 요청 수 (접속자 IP마다, 서버 전체). 0(기본)이면 제한하지 않는다. 공개 주소에서 키 요금을 묶고 싶을 때 쓴다
CHAT_LIMIT_PER_MIN = int(os.environ.get("CHAT_LIMIT_PER_MIN", "0"))
CHAT_LIMIT_TOTAL_PER_MIN = int(os.environ.get("CHAT_LIMIT_TOTAL_PER_MIN", "0"))

PREDICT_YEAR = 2025

# 속성 이름 (자료의 영문 키 → 화면 표기)
ATTRIBUTE_LABELS = {
    "SEX": "성별",
    "AGE": "연령",
    "HOUSING": "주택유형",
    "TENURE": "점유형태",
    "EMPLOYMENT": "고용형태",
    "COMMUTE": "통근·통학",
    "RESIDENCE_YEARS": "거주기간",
    "RELIGION": "종교",
}

# 집단·문항을 빼고 학습한 어댑터를 견줄 기준: 같은 것을 보고 학습한 어댑터
REFERENCE_ADAPTER = "exp1"

# 어댑터 세 개. 학습에서 뺀 집단·문항은 정리본 build_results_v2.py의 EXP2_GROUPS, EXP3_QKEYS와 같다.
ADAPTERS = {
    "exp1": {
        "label": "전체 학습 어댑터",
        "short": "2023·2024년 전체로 학습",
        "description": "2023·2024년 응답으로 학습하고 2025년을 예측한다 (시험 1).",
        "pred_file": "03_예측/시험1_미래예측/pred_bllossom-8b-b128-lr5e-5_suwon-v2-full_1003857.json",
        "held_out_groups": [],
        "held_out_questions": [],
    },
    "exp2": {
        "label": "집단 제외 어댑터",
        "short": "7개 집단을 빼고 학습",
        "description": "속성마다 한 집단씩, 모두 7개 집단의 응답을 한 번도 보여 주지 않고 학습했다 (시험 2).",
        "pred_file": "03_예측/시험2_미관측집단/pred_bllossom-8b-b128-lr5e-5_suwon-v2-exp2_1006787.json",
        "held_out_groups": [
            ["AGE", "50대"], ["HOUSING", "아파트"], ["TENURE", "자가"],
            ["EMPLOYMENT", "상용직 임금근로자"], ["COMMUTE", "통근·통학을 한다"],
            ["RESIDENCE_YEARS", "20년 이상"], ["RELIGION", "없음"],
        ],
        "held_out_questions": [],
    },
    "exp3": {
        "label": "문항 제외 어댑터",
        "short": "4개 문항을 빼고 학습",
        "description": "문항 4개를 모든 연도에서 빼고 학습했다 (시험 3).",
        "pred_file": "03_예측/시험3_새질문/pred_bllossom-8b-b128-lr5e-5_suwon-v2-exp3_1006789.json",
        "held_out_groups": [],
        "held_out_questions": ["q51_1_W2025", "q92_1_W2025", "q120_1_W2025", "q128_2_W2025"],
    },
}

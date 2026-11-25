"""Hugging Face Spaces(Docker)에 올린다.

    pip install huggingface_hub
    hf auth login                                   # 쓰기 권한 토큰 (https://huggingface.co/settings/tokens)
    python scripts/deploy_hf.py 아이디/space이름     # 처음이면 Space를 만든다
    python scripts/deploy_hf.py 아이디/space이름 --set-key    # .env(또는 환경 변수)의 ANTHROPIC_API_KEY를 Space Secret으로 넣는다
    python scripts/deploy_hf.py 아이디/space이름 --private    # 새로 만들 때 비공개로

올리는 것은 마지막 커밋(git HEAD)의 파일 가운데 앱에 필요한 것뿐이다. 커밋하지 않은 변경은 올라가지 않는다.
Space는 Dockerfile로 이미지를 만들어 띄운다 (처음 빌드는 5~10분).
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 이미지에 들어가는 것 (Dockerfile의 COPY와 맞춘다)
INCLUDE = ("Dockerfile", ".dockerignore", "backend/suwon_chat/", "data/", "reports/", "concepts/", "frontend/")


def export_head(dest: Path) -> None:
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        members = [m for m in t.getmembers() if m.name.startswith(INCLUDE)]
        t.extractall(dest, members=members, filter="data")
    missing = [p for p in INCLUDE if not (dest / p).exists()]
    if missing:
        sys.exit(f"마지막 커밋에 없는 파일: {missing}. 먼저 커밋한다.")
    # Space 설정(머리말)이 든 소개. 이것도 마지막 커밋의 것을 쓴다
    card = subprocess.run(["git", "show", "HEAD:deploy/hf/README.md"], cwd=ROOT, check=True, capture_output=True).stdout
    (dest / "README.md").write_bytes(card)


def read_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        # 서버(config._load_dotenv)처럼 처음 나온 값을 쓴다
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip().removeprefix("export ").strip()
            if line.startswith("ANTHROPIC_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                if key:
                    break
    if not key:
        sys.exit("ANTHROPIC_API_KEY가 환경 변수에도 .env에도 없다.")
    return key


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("space", help="아이디/space이름")
    ap.add_argument("--private", action="store_true", help="Space를 새로 만들 때 비공개로")
    ap.add_argument("--set-key", action="store_true", help="ANTHROPIC_API_KEY를 Space Secret으로 넣는다")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    api = HfApi()

    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    if dirty.strip():
        print("주의: 커밋하지 않은 변경이 있다. 마지막 커밋만 올라간다.")

    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    if args.set_key:
        api.add_space_secret(args.space, "ANTHROPIC_API_KEY", read_key())
        print("ANTHROPIC_API_KEY를 Space Secret으로 넣었다.")

    with tempfile.TemporaryDirectory() as tmp:
        export_head(Path(tmp))
        # 지난번에 올렸다가 이번에 빠진 파일은 지운다
        api.upload_folder(folder_path=tmp, repo_id=args.space, repo_type="space",
                          delete_patterns=["*"], commit_message="앱 올리기")
    print(f"올렸다: https://huggingface.co/spaces/{args.space}  (빌드 상태는 그 페이지의 Logs)")


if __name__ == "__main__":
    main()

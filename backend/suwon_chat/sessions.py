"""대화 기록. 서버 메모리에만 둔다. 서버를 끄면 모두 사라진다 (시연용: 파일이나 DB에 남기지 않는다).

화면이 보낸 메시지 목록을 그대로 보관했다가 돌려준다. 서버는 내용을 해석하지 않는다.
기록은 브라우저마다 따로 둔다(owner). 공개 주소로 배포했을 때 다른 접속자의 대화가 보이지 않게 한다.
"""
from __future__ import annotations

import threading
import time

MAX_SESSIONS = 30         # 브라우저 하나에 두는 대화 수. 넘으면 가장 오래 손대지 않은 대화부터 버린다
MAX_TOTAL = 500           # 서버 전체. 넘으면 누구의 것이든 가장 오래 손대지 않은 대화부터 버린다


class SessionStore:
    def __init__(self, max_sessions: int = MAX_SESSIONS, max_total: int = MAX_TOTAL):
        self.max_sessions, self.max_total = max_sessions, max_total
        self._lock = threading.Lock()
        self._items: dict[tuple[str, str], dict] = {}     # (owner, sid) → 대화

    def save(self, owner: str, sid: str, title: str, messages: list[dict]) -> dict:
        now = time.time()
        with self._lock:
            old = self._items.get((owner, sid))
            item = {"id": sid, "owner": owner, "title": title.strip() or "새 대화", "messages": messages,
                    "created_at": old["created_at"] if old else now, "updated_at": now}
            self._items[(owner, sid)] = item
            self._drop_oldest([k for k in self._items if k[0] == owner], self.max_sessions)
            self._drop_oldest(list(self._items), self.max_total)
            return self._summary(item)

    def _drop_oldest(self, keys: list[tuple[str, str]], limit: int) -> None:
        for k in sorted(keys, key=lambda k: self._items[k]["updated_at"])[:max(0, len(keys) - limit)]:
            del self._items[k]

    def get(self, owner: str, sid: str) -> dict | None:
        with self._lock:
            item = self._items.get((owner, sid))
            if not item:
                return None
            return {k: v for k, v in item.items() if k != "owner"}

    def delete(self, owner: str, sid: str) -> bool:
        with self._lock:
            return self._items.pop((owner, sid), None) is not None

    def listing(self, owner: str) -> list[dict]:
        """그 브라우저의 대화를 최근에 손댄 것부터"""
        with self._lock:
            items = sorted((s for (o, _), s in self._items.items() if o == owner),
                           key=lambda s: s["updated_at"], reverse=True)
            return [self._summary(s) for s in items]

    @staticmethod
    def _summary(s: dict) -> dict:
        return {"id": s["id"], "title": s["title"], "updated_at": s["updated_at"],
                "count": sum(1 for m in s["messages"] if m.get("role") == "user")}

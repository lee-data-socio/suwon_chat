"""화면과 대화 LLM에 줄 자료를 만든다. 화면에 나오는 모든 숫자는 여기서 계산한다."""
from __future__ import annotations

import re
from statistics import mean

from . import config
from .metrics import display_dist, distance, is_nominal, mean_score, pearson, scale_range
from .predict import PredictionBackend
from .prompt import REFUSAL, with_refusal
from .store import Question, Store


SMALL_SAMPLE = 100   # 이 인원 이하인 집단은 실측 자체가 흔들린다
NEW_MAX_OPTIONS = 11  # 새 문항의 보기 수 상한. 학습한 문항은 무응답까지 12개(A~L)가 가장 많았다


class NotFound(Exception):
    pass


class Unsupported(Exception):
    """지금 켜 둔 예측 방식으로는 할 수 없는 요청."""


class Invalid(Exception):
    """요청한 값이 잘못됐다."""


def label_offset(q: Question) -> float:
    """보기 표기의 숫자와 자료의 순서 값이 일정하게 어긋나는 문항의 보정값.

    '0(최하)'~'10(최상)' 문항은 자료에 1~11로 들어 있다. 화면에는 보기에 적힌 숫자로 평균을 보여야 한다.
    """
    offsets = set()
    for label, o in zip(q.options, q.ordinal):
        if o < 0:
            continue
        m = re.match(r"\s*(-?\d+)", label)
        if not m:
            return 0.0
        offsets.add(int(m.group(1)) - o)
    return offsets.pop() if len(offsets) == 1 else 0.0


def _avg(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


class Service:
    def __init__(self, store: Store, backend: PredictionBackend):
        self.store = store
        self.backend = backend
        self._question_error = self._question_errors()

    # ---- 목록 -------------------------------------------------------------
    def meta(self) -> dict:
        year = config.PREDICT_YEAR
        return {
            "predict_year": year,
            "source": self.backend.source,
            "reference_adapter": config.REFERENCE_ADAPTER,
            "adapters": [
                {"id": k, "label": v["label"], "short": v["short"], "description": v["description"],
                 "held_out_groups": [{"attribute": a, "attribute_label": config.ATTRIBUTE_LABELS[a], "group": g}
                                     for a, g in v["held_out_groups"]],
                 "held_out_questions": v["held_out_questions"]}
                for k, v in config.ADAPTERS.items()],
            "attributes": [
                {"id": a, "label": config.ATTRIBUTE_LABELS[a],
                 "groups": [{"group": g, "n": self.store.group_n.get((year, a, g))} for g in self.store.groups[a]]}
                for a in config.ATTRIBUTE_LABELS],
            "self_check": self.store.self_check,
        }

    def _question_errors(self) -> dict[str, float]:
        """문항마다 기본 모델의 평균 오차 (33개 집단 평균). 문항 고르는 화면에서 쓴다."""
        out = {}
        for q in self.store.target_questions:
            errs = []
            for attr, groups in self.store.groups.items():
                for g in groups:
                    row = self.store.predictions[(config.REFERENCE_ADAPTER, q.qkey, attr, g)]
                    errs.append(distance(row["gold"], row["lora"], q.ordinal))
            out[q.qkey] = mean(errs)
        return out

    def question_summary(self, q: Question) -> dict:
        return {
            "qkey": q.qkey, "text": q.text, "stem": q.stem, "item": q.item, "survey_no": q.survey_no,
            "scale_type": q.scale_type, "options": q.options, "three_year": q.three_year,
            "error": round(self._question_error[q.qkey], 4),
            "error_metric": "tv" if is_nominal(q.ordinal) else "wd",
            "held_out_in": [k for k, v in config.ADAPTERS.items() if q.qkey in v["held_out_questions"]],
        }

    def questions(self, query: str = "", limit: int | None = None) -> list[dict]:
        items = self.store.target_questions
        tokens = [t for t in query.lower().split() if t]
        if tokens:
            # 검색어가 많이 들어간 문항부터. 같으면 조사표 순서를 지킨다.
            scored = []
            for i, q in enumerate(items):
                hay = f"{q.text} {' '.join(q.options)} {q.qkey}".lower()
                hits = sum(t in hay for t in tokens)
                if hits:
                    scored.append((-hits, i, q))
            scored.sort(key=lambda x: x[:2])
            items = [q for _, _, q in scored]
        out = [self.question_summary(q) for q in items]
        return out[:limit] if limit else out

    # ---- 예측과 실측 ------------------------------------------------------
    def prediction(self, qkey: str, attribute: str, adapter: str) -> dict:
        q = self.store.questions.get(qkey)
        if q is None or q.year != config.PREDICT_YEAR:
            raise NotFound(f"{config.PREDICT_YEAR}년 문항이 아니다: {qkey}")
        if attribute not in self.store.groups:
            raise NotFound(f"없는 속성: {attribute}")
        if adapter not in config.ADAPTERS:
            raise NotFound(f"없는 어댑터: {adapter}")
        spec = config.ADAPTERS[adapter]
        n = len(q.ordinal)
        nominal = is_nominal(q.ordinal)
        rng = scale_range(q.ordinal)
        off = label_offset(q)

        def score(dist):
            m = mean_score(dist, q.ordinal)
            return None if m is None else m + off

        held_groups = {g for a, g in spec["held_out_groups"] if a == attribute}
        prev_q = {y: self.store.previous(q, y) for y in (2023, 2024)}
        preds = self.backend.predict(qkey, attribute, adapter)
        ref_id = config.REFERENCE_ADAPTER
        reference = self.backend.predict(qkey, attribute, ref_id) if adapter != ref_id else None

        groups = []
        for g in self.store.groups[attribute]:
            gold = self.store.predictions[(ref_id, qkey, attribute, g)]["gold"]   # 2025년 실측은 어느 파일이나 같다
            lora, base = preds[g]["lora"], preds[g]["base"]
            history = []
            for y, pq in prev_q.items():
                dist = self.store.actual.get((pq.qkey, attribute, g)) if pq else None
                if dist is not None:
                    history.append({"year": y, "dist": display_dist(dist, n), "mean": score(dist),
                                    "error": distance(gold, dist, q.ordinal)})
            last = next((h for h in history if h["year"] == config.PREDICT_YEAR - 1), None)
            row = {
                "group": g,
                "n": self.store.group_n.get((config.PREDICT_YEAR, attribute, g)),
                "small_sample": (self.store.group_n.get((config.PREDICT_YEAR, attribute, g)) or 0) <= SMALL_SAMPLE,
                "held_out": g in held_groups,
                "predicted": display_dist(lora, n),
                "actual": display_dist(gold, n),
                "zero_shot": display_dist(base, n),
                "predicted_mean": score(lora),
                "actual_mean": score(gold),
                "zero_shot_mean": score(base),
                "error": distance(gold, lora, q.ordinal),
                "zero_shot_error": distance(gold, base, q.ordinal),
                "last_year_error": last["error"] if last else None,
                "lower_bound": self.store.lower_bound.get((qkey, attribute, g)),
                "history": history,
                "reference": None,
            }
            if reference is not None:
                ref = reference[g]["lora"]
                row["reference"] = {"adapter": ref_id, "label": config.ADAPTERS[ref_id]["label"],
                                    "predicted": display_dist(ref, n),
                                    "predicted_mean": score(ref),
                                    "error": distance(gold, ref, q.ordinal)}
            groups.append(row)

        def last_mean(r):
            h = next((h for h in r["history"] if h["year"] == config.PREDICT_YEAR - 1), None)
            return h["mean"] if h else None

        pm = [r["predicted_mean"] for r in groups]
        am = [r["actual_mean"] for r in groups]
        lm = [last_mean(r) for r in groups]
        has_means = not nominal and all(v is not None for v in pm + am)
        width = (rng[1] - rng[0]) if rng else None
        error_mean = mean(r["error"] for r in groups)
        summary = {
            # 순서형·이분형은 WD, 명목형은 TV. 둘 다 0~1이고 작을수록 가깝다.
            "error_metric": "tv" if nominal else "wd",
            "error": error_mean,
            # 오차를 사람이 읽는 단위로 바꾼 값. 순서형은 척도 점수, 이분형·명목형은 퍼센트포인트.
            "error_readable": self._readable(q, error_mean, width),
            "zero_shot_error": mean(r["zero_shot_error"] for r in groups),
            "last_year_error": _avg([r["last_year_error"] for r in groups]) if all(
                r["last_year_error"] is not None for r in groups) else None,
            "lower_bound": _avg([r["lower_bound"] for r in groups]),
            "reference_error": mean(r["reference"]["error"] for r in groups) if reference is not None else None,
            # 집단 평균의 높낮이가 실제와 같은 방향인지 (집단 3개 이상일 때만)
            "order_corr": pearson(pm, am) if has_means else None,
            "last_year_order_corr": pearson(lm, am) if has_means and all(v is not None for v in lm) else None,
            # 집단 사이 평균의 벌어진 정도 (최대 − 최소)
            "spread_predicted": (max(pm) - min(pm)) if has_means else None,
            "spread_actual": (max(am) - min(am)) if has_means else None,
        }
        return {
            "source": self.backend.source,
            "experimental": False,
            "predict_year": config.PREDICT_YEAR,
            "adapter": {"id": adapter, "label": spec["label"], "short": spec["short"],
                        "description": spec["description"]},
            "attribute": {"id": attribute, "label": config.ATTRIBUTE_LABELS[attribute]},
            "question": {
                **self.question_summary(q),
                "ordinal": q.ordinal,
                # 보기마다 평균 계산에 쓰는 점수 ('잘 모르겠다'처럼 척도 밖인 보기는 None)
                "option_values": [None if o < 0 or nominal else o + off for o in q.ordinal],
                "scale_min": rng[0] + off if rng else None,
                "scale_max": rng[1] + off if rng else None,
                "scored": q.scale_type == "순서형" and q.three_year,
                "held_out": qkey in spec["held_out_questions"],
                "history_years": [y for y, pq in prev_q.items() if pq is not None],
            },
            "groups": groups,
            "summary": summary,
        }

    # ---- 새 문항 (실시간 예측에서만) ------------------------------------------
    def can_predict_new(self) -> bool:
        return hasattr(self.backend, "predict_new")

    def new_prediction(self, text: str, options: list[str], ordered: bool, attribute: str, adapter: str,
                       off_scale: list[str] | None = None) -> dict:
        """목록에 없는 문항의 예측. 실측이 없으므로 오차도 없다. 검증되지 않은 실험적 값이다.

        `off_scale`은 '잘 모르겠다'처럼 척도 밖에 있는 보기다. 막대에는 나오지만 평균에서는 뺀다.
        """
        if not self.can_predict_new():
            raise Unsupported("새 문항 예측은 모델을 직접 돌리는 실시간 버전에서만 된다")
        if attribute not in self.store.groups:
            raise NotFound(f"없는 속성: {attribute}")
        if adapter not in config.ADAPTERS:
            raise NotFound(f"없는 어댑터: {adapter}")
        text = (text or "").strip()
        shown = [o for o in with_refusal(options or []) if o != REFUSAL]
        if not text:
            raise Invalid("문항 문구가 비어 있다")
        if not 2 <= len(shown) <= NEW_MAX_OPTIONS:
            raise Invalid(f"보기는 2~{NEW_MAX_OPTIONS}개여야 한다 (지금 {len(shown)}개)")
        if len(set(shown)) != len(shown):
            raise Invalid("같은 보기가 두 번 들어 있다")
        outside = {o.strip() for o in (off_scale or [])}
        if outside - set(shown):
            raise Invalid(f"척도 밖 보기가 보기 목록에 없다: {sorted(outside - set(shown))}")
        n = len(shown)
        on_scale = [o for o in shown if o not in outside]
        kind = "이분형" if len(on_scale) == 2 and not outside else ("순서형" if ordered and len(on_scale) >= 2 else "명목형")
        if kind == "명목형":
            ordinal = [1.0] * n
        else:                       # 척도 안의 보기에만 1, 2, 3… 을 매기고 척도 밖 보기는 -1
            rank = {o: float(i + 1) for i, o in enumerate(on_scale)}
            ordinal = [rank.get(o, -1.0) for o in shown]
        q = Question(qkey="", var="", year=0, scale_type=kind, survey_no="", stem=text, item="", text=text,
                     options=shown, all_options=shown + [REFUSAL], ordinal=ordinal, three_year=False,
                     same_options=False)
        off = label_offset(q) if kind == "순서형" else 0.0
        rng = scale_range(ordinal)
        preds = self.backend.predict_new(text, q.all_options, attribute, adapter)

        def score(dist):
            m = mean_score(dist, ordinal)
            return None if m is None else m + off

        groups = []
        for g in self.store.groups[attribute]:
            size = self.store.group_n.get((config.PREDICT_YEAR, attribute, g))
            groups.append({
                "group": g, "n": size, "small_sample": (size or 0) <= SMALL_SAMPLE, "held_out": False,
                "predicted": display_dist(preds[g]["lora"], n), "zero_shot": display_dist(preds[g]["base"], n),
                "predicted_mean": score(preds[g]["lora"]), "zero_shot_mean": score(preds[g]["base"]),
                "actual": None, "actual_mean": None, "error": None, "zero_shot_error": None,
                "last_year_error": None, "lower_bound": None, "history": [], "reference": None,
            })
        means = [g["predicted_mean"] for g in groups]
        spec = config.ADAPTERS[adapter]
        return {
            "source": self.backend.source,
            "experimental": True,
            "note": "실측이 없는 새 문항입니다. 오차를 알 수 없는, 검증되지 않은 실험적 예측입니다.",
            "predict_year": None,
            "adapter": {"id": adapter, "label": spec["label"], "short": spec["short"], "description": spec["description"]},
            "attribute": {"id": attribute, "label": config.ATTRIBUTE_LABELS[attribute]},
            "question": {
                "qkey": None, "text": text, "stem": text, "item": "", "survey_no": "", "scale_type": kind,
                "options": shown, "three_year": False, "error": None, "error_metric": None, "held_out_in": [],
                "ordinal": ordinal,
                "option_values": [None if kind == "명목형" or o < 0 else o + off for o in ordinal],
                "scale_min": rng[0] + off if rng else None, "scale_max": rng[1] + off if rng else None,
                "scored": False, "held_out": False, "history_years": [],
            },
            "groups": groups,
            "summary": {
                "error_metric": None, "error": None, "error_readable": None, "zero_shot_error": None,
                "last_year_error": None, "lower_bound": None, "reference_error": None, "order_corr": None,
                "last_year_order_corr": None,
                "spread_predicted": (max(means) - min(means)) if all(m is not None for m in means) else None,
                "spread_actual": None,
            },
        }

    def new_prediction_brief(self, p: dict) -> dict:
        """새 문항 예측을 대화 LLM에 줄 요약."""
        q = p["question"]
        pct = lambda v: round(v * 100, 1)
        out = {
            "주의": "실측이 없는 새 문항이다. 오차를 알 수 없고 검증되지 않은 실험적 예측이다. 이 점을 답변 첫머리에 밝힌다.",
            "문항": {"문구": q["text"], "종류": q["scale_type"], "보기": q["options"]},
            "속성": p["attribute"]["label"], "어댑터": p["adapter"]["label"], "자료_출처": "실시간",
        }
        if q["scale_type"] == "순서형":
            scored = [(o, v) for o, v in zip(q["options"], q["option_values"]) if v is not None]
            out["문항"]["점수_방향"] = f"평균이 높을수록 '{scored[-1][0]}' 쪽이고 낮을수록 '{scored[0][0]}' 쪽이다."
            out["집단_평균_벌어짐_예측"] = round(p["summary"]["spread_predicted"], 2)
        rows = []
        for g in p["groups"]:
            row = {"집단": g["group"]}
            if q["scale_type"] == "순서형":
                row["예측_평균"] = round(g["predicted_mean"], 2)
            row["예측_분포_퍼센트"] = [pct(v) for v in g["predicted"]]
            rows.append(row)
        out["집단별"] = rows
        return out

    @staticmethod
    def _mean_phrase(diff: float, scored: list) -> str:
        if abs(diff) < 0.005:
            return "예측 평균과 실측 평균이 같다"
        side = scored[-1][0] if diff > 0 else scored[0][0]
        return f"예측 평균이 실측보다 {abs(diff):.2f}점 {'높다' if diff > 0 else '낮다'} ('{side}' 쪽으로 치우침)"

    @staticmethod
    def _order(groups: list, predicted, actual, what: str) -> dict:
        """집단을 값이 높은 순으로 세운 것. '순서가 같다'는 말은 이 값을 보고만 하게 한다."""
        by_pred = [g["group"] for g in sorted(groups, key=predicted, reverse=True)]
        by_actual = [g["group"] for g in sorted(groups, key=actual, reverse=True)]
        return {"설명": f"{what} 높은 집단부터", "예측": by_pred, "실측": by_actual,
                "순서가_완전히_같음": by_pred == by_actual}

    @staticmethod
    def _readable(q: Question, error: float, width: float | None) -> dict:
        if q.scale_type == "순서형" and width:
            points = int(round(width)) + 1
            return {"unit": "points", "value": error * width, "scale_points": points,
                    "text": f"{points}점 척도에서 약 {error * width:.2f}점"}
        if q.scale_type == "이분형":
            # 보기가 둘이면 WD는 한 보기의 비율 차이와 같다
            return {"unit": "percent", "value": error * 100, "scale_points": None,
                    "text": f"비율 차이 약 {error * 100:.1f}%p"}
        # 명목형(TV): 실측과 맞추려면 다른 보기로 옮겨야 하는 응답의 비율
        return {"unit": "percent", "value": error * 100, "scale_points": None,
                "text": f"응답의 약 {error * 100:.1f}%가 실측과 다른 보기에 있음"}

    # ---- 집단 비교 · 전체 집단 탐색 (대화 LLM의 도구) -------------------------------
    # 두 도구 모두 집단 사이의 차이를 '이 문항에서 모델이 틀리는 정도(예측 오차)'와 같은 잣대로 잰다.
    # 차이 = 두 집단의 예측 분포 사이의 거리, 오차 = 예측 분포와 실측 분포 사이 거리의 집단 평균.
    # 순서형·이분형은 WD, 명목형은 TV라 둘이 같은 단위다.

    @staticmethod
    def _gap_text(q: Question, gap: float, width: float | None) -> str:
        if q.scale_type == "순서형" and width:
            return f"{int(round(width)) + 1}점 척도에서 약 {gap * width:.2f}점"
        if q.scale_type == "이분형":
            return f"비율 차이 약 {gap * 100:.1f}%p"
        return f"응답의 약 {gap * 100:.1f}%가 서로 다른 보기에 있음"

    @staticmethod
    def _width(p: dict) -> float | None:
        q = p["question"]
        return (q["scale_max"] - q["scale_min"]) if q["scale_max"] is not None else None

    @staticmethod
    def _group_value(p: dict, g: dict, option_index: int | None = None) -> tuple[str, float | None]:
        """집단 하나를 줄 세울 값. 순서형은 예측 평균, 이분형은 첫 보기 비율, 명목형은 고른 보기의 비율."""
        q = p["question"]
        if q["scale_type"] == "순서형" and g["predicted_mean"] is not None:
            return "예측_평균", round(g["predicted_mean"], 2)
        i = 0 if option_index is None else option_index
        return f"예측_'{q['options'][i]}'_비율_퍼센트", round(g["predicted"][i] * 100, 1)

    def compare_groups(self, qkey: str, attribute: str, group_a: str, group_b: str, adapter: str) -> dict:
        """같은 속성의 두 집단을 견주어, 예측의 차이가 이 문항의 예측 오차를 넘는지 판정한다."""
        p = self.prediction(qkey, attribute, adapter)
        rows = {g["group"]: g for g in p["groups"]}
        for g in (group_a, group_b):
            if g not in rows:
                raise NotFound(f"{p['attribute']['label']}에 없는 집단: {g}. 있는 집단: {', '.join(rows)}")
        if group_a == group_b:
            raise Invalid("서로 다른 두 집단을 골라야 한다")
        q = self.store.questions[qkey]
        width = self._width(p)
        a, b = rows[group_a], rows[group_b]
        gap = distance(a["predicted"], b["predicted"], q.ordinal)
        error = p["summary"]["error"]
        exceeds = gap > error
        gap_text = self._gap_text(q, gap, width)
        error_text = f"{self._readable(q, error, width)['text']} ({p['attribute']['label']} 집단 기준)"

        def row(g):
            name, value = self._group_value(p, g)
            out = {"집단": g["group"], "응답자수": g["n"], "표본_적음": bool(g["n"] and g["n"] <= SMALL_SAMPLE),
                   "학습에서_뺀_집단": g["held_out"], name: self._shown(q, value)}
            if is_nominal(q.ordinal):
                out["예측_분포_퍼센트"] = dict(zip(q.options, (round(v * 100, 1) for v in g["predicted"])))
            # 지난 조사(2023·2024년)의 실제 값. 예측과 견줄 참고 값이다 (없으면 넣지 않는다)
            years = {f"{h['year']}년": h for h in g["history"] or []}
            if years and q.scale_type == "순서형":
                out["지난_조사_평균"] = {y: round(h["mean"], 2) for y, h in years.items() if h["mean"] is not None}
            elif years and q.scale_type == "이분형":
                out[f"지난_조사_'{q.options[0]}'_비율_퍼센트"] = {y: round(h["dist"][0] * 100, 1) for y, h in years.items()}
            elif years:
                out["지난_조사_분포_퍼센트"] = {y: dict(zip(q.options, (round(v * 100, 1) for v in h["dist"])))
                                         for y, h in years.items()}
            return out

        if exceeds:
            verdict = (f"두 집단의 예측 차이({gap_text})가 이 문항의 예측 오차({error_text})보다 크다. "
                       "이 예측으로 두 집단이 다르게 답할 것이라고 말할 수 있다. "
                       "이 AI는 집단 차이를 실제보다 작게 예측하는 경우가 많아 실제 차이는 이보다 클 수 있다.")
        else:
            verdict = (f"두 집단의 예측 차이({gap_text})가 이 문항의 예측 오차({error_text}) 안에 있다. "
                       "이 예측만으로는 두 집단이 다르게 답한다고 단정할 수 없다.")
        small = [g["group"] for g in (a, b) if g["n"] and g["n"] <= SMALL_SAMPLE]
        return {
            "문항": {"qkey": qkey, "문구": q.text, "종류": q.scale_type, "보기": q.options},
            "속성": p["attribute"]["label"], "어댑터": p["adapter"]["label"],
            "집단": [row(a), row(b)],
            "두_집단_예측_차이_읽기": gap_text,
            "예측_오차_읽기": error_text,
            "오차를_넘음": exceeds,
            "판정": verdict,
            "주의": (f"{', '.join(small)}은(는) 응답자가 {SMALL_SAMPLE}명 이하라 실측 자체가 흔들린다." if small else None),
        }

    @staticmethod
    def _shown(q: Question, value: float | None) -> str | None:
        """값을 끝자리 0까지 살린 글자로 준다 (5.9와 5.69가 나란히 있으면 5.9가 작아 보인다)."""
        if value is None:
            return None
        return f"{value:.2f}" if q.scale_type == "순서형" else f"{value:.1f}"

    def explore_groups(self, qkey: str, adapter: str, option: str | None = None, top: int = 3) -> dict:
        """모든 속성의 집단(33개)을 예측해, 같은 속성의 다른 집단보다 가장 높은·낮은 집단을 찾는다.

        예측 모델은 속성마다 전체 수준을 조금씩 다르게 낸다(같은 문항인데 점유형태로 나눈 평균과 거주기간으로 나눈
        평균이 다르다). 값 그대로 한 줄로 세우면 수준이 높게 나온 속성의 집단이 위를 다 채우므로, 각 집단을
        '같은 속성 집단들의 평균에서 얼마나 벗어났나'로 세운다. 벗어난 정도는 그 속성의 예측 오차와 견준다.
        """
        q = self.store.questions.get(qkey)
        if q is None or q.year != config.PREDICT_YEAR:
            raise NotFound(f"{config.PREDICT_YEAR}년 문항이 아니다: {qkey}")
        option_index = None
        if q.scale_type == "이분형" and option in q.options:
            option_index = q.options.index(option)       # 기준 보기를 정하면 그 보기의 비율로 세운다
        if q.scale_type == "명목형":
            if not option or option not in q.options:
                raise Invalid(f"명목형 문항은 어느 보기의 비율로 줄 세울지 option에 보기 문구를 그대로 넣어야 한다. "
                              f"보기: {', '.join(q.options)}")
            option_index = q.options.index(option)
        rows, first = [], None
        unit = "점" if q.scale_type == "순서형" else "%p"
        for attribute in config.ATTRIBUTE_LABELS:
            p = self.prediction(qkey, attribute, adapter)
            first = first or p
            width = self._width(p)
            values = [(g, self._group_value(p, g, option_index)[1]) for g in p["groups"]]
            values = [(g, v) for g, v in values if v is not None]
            if not values:
                continue
            base = mean(v for _, v in values)
            error = p["summary"]["error"]
            # 오차를 값과 같은 단위로: 순서형은 점, 비율은 %p (명목형 TV는 대략 같은 단위로 본다)
            error_in_unit = error * width if q.scale_type == "순서형" and width else error * 100
            for g, v in values:
                rows.append({"속성": p["attribute"]["label"], "속성_id": attribute, "집단": g["group"],
                             "응답자수": g["n"], "표본_적음": bool(g["n"] and g["n"] <= SMALL_SAMPLE),
                             "값": v, "차이": v - base, "_error": error_in_unit,
                             "_error_text": self._readable(q, error, width)["text"]})
        if not rows:
            raise Unsupported("이 문항은 집단을 줄 세울 값이 없다")
        rows.sort(key=lambda r: r["차이"], reverse=True)
        name = self._group_value(first, first["groups"][0], option_index)[0]

        def shown(r):
            return {"속성": r["속성"], "집단": r["집단"], "응답자수": r["응답자수"], "표본_적음": r["표본_적음"],
                    name: self._shown(q, r["값"]),
                    "같은_속성_평균과의_차이": f"{r['차이']:+.2f}{unit}" if unit == "점" else f"{r['차이']:+.1f}{unit}"}

        def standout(r):
            beyond = abs(r["차이"]) > r["_error"]
            return {"집단": r["집단"], "속성": r["속성"], "오차를_넘음": beyond,
                    "판정": (f"{r['속성']}의 다른 집단보다 {abs(r['차이']):.2f}{unit} "
                           f"{'높다' if r['차이'] > 0 else '낮다'}. {r['속성']} 집단의 예측 오차({r['_error_text']})"
                           f"{'보다 크다.' if beyond else ' 안에 있어 두드러진다고 단정할 수 없다.'}")}

        out = {
            "문항": {"qkey": qkey, "문구": q.text, "종류": q.scale_type, "보기": q.options},
            "어댑터": first["adapter"]["label"],
            "기준": name,
            "줄_세운_방법": ("각 집단을 같은 속성 집단들의 평균에서 얼마나 벗어났는지(같은_속성_평균과의_차이)로 줄 세웠다. "
                        "예측 모델은 속성마다 전체 수준을 조금씩 다르게 내므로 값 그대로 세우지 않는다. "
                        "그래서 순위는 '자기 속성 안에서 두드러진 정도'다."),
            "집단_수": len(rows),
            "가장_높은_집단": [shown(r) for r in rows[:top]],
            "가장_낮은_집단": [shown(r) for r in rows[-top:][::-1]],
            "가장_높은_집단_판정": standout(rows[0]),
            "가장_낮은_집단_판정": standout(rows[-1]),
            "읽는_법": ("속성이 다른 집단끼리도 한 줄로 세웠다. 한 사람이 여러 속성의 집단에 함께 속하므로 서로 겹치는 집단이다. "
                      "순위가 이웃한 집단 사이의 작은 차이는 예측 오차 안에 있으므로 순서를 단정하지 않는다."),
        }
        if q.scale_type == "순서형":
            scored = [(o, v) for o, v in zip(first["question"]["options"], first["question"]["option_values"])
                      if v is not None]
            if scored:
                out["점수_방향"] = f"평균이 높을수록 '{scored[-1][0]}' 쪽이고 낮을수록 '{scored[0][0]}' 쪽이다."
        out["_top_attribute"] = rows[0]["속성_id"]
        return out

    # ---- 대화 LLM에 줄 요약 ------------------------------------------------
    def prediction_brief(self, qkey: str, attribute: str, adapter: str) -> dict:
        """대화 LLM에는 차트 자료 전체가 아니라 문장에 쓸 요약만 준다. 차트 자료는 화면으로 직접 간다.

        모델이 숫자를 잘못 읽지 않도록 문항 종류에 맞는 값만 준다. 순서형은 평균과 점수의 방향,
        이분형은 첫 보기의 비율(평균 1.35 같은 값은 주지 않는다), 명목형은 분포만.
        """
        p = self.prediction(qkey, attribute, adapter)
        s, q = p["summary"], p["question"]
        question = self.store.questions[qkey]
        kind = q["scale_type"]
        width = (q["scale_max"] - q["scale_min"]) if q["scale_max"] is not None else None
        r4 = lambda v: None if v is None else round(v, 4)
        r2 = lambda v: None if v is None else round(v, 2)
        pct = lambda v: None if v is None else round(v * 100, 1)
        read = lambda v: None if v is None else self._readable(question, v, width)["text"]

        out = {
            "문항": {"qkey": q["qkey"], "문구": q["text"], "종류": kind, "보기": q["options"],
                    "채점범위": q["scored"], "이_어댑터가_학습에서_뺀_문항": q["held_out"]},
            "속성": p["attribute"]["label"],
            "어댑터": p["adapter"]["label"],
            "자료_출처": "사전 계산" if p["source"] == "precomputed" else "실시간",
            # 이 문항이 같은 문구·보기로 있었던 지난 조사 연도. 비어 있으면 지난 조사 값을 말하지 않는다
            "지난_조사_연도": q["history_years"],
            "오차_지표": ("0~1, 작을수록 가까움. 연구용 지표라 답변에는 숫자 대신 `_읽기` 표현을 쓴다"),
            "평균_오차": r4(s["error"]),
            "평균_오차_읽기": s["error_readable"]["text"],
            "학습_전_모델_오차": r4(s["zero_shot_error"]),
            "학습_전_모델_오차_읽기": read(s["zero_shot_error"]),
            "작년_실측을_그대로_쓴_경우_오차": r4(s["last_year_error"]),
            "작년_실측을_그대로_쓴_경우_오차_읽기": read(s["last_year_error"]),
            "사람_응답의_표본오차_하한": r4(s["lower_bound"]),
            # 같은 집단·문항을 보고 학습한 전체 학습 어댑터의 오차 (집단 제외·문항 제외 어댑터일 때만)
            "전체학습_어댑터_오차": r4(s["reference_error"]),
            "전체학습_어댑터_오차_읽기": read(s["reference_error"]),
        }
        if kind == "순서형":
            scored = [(o, v) for o, v in zip(q["options"], q["option_values"]) if v is not None]
            out["문항"]["보기별_점수"] = {o: v for o, v in scored}
            out["문항"]["점수_방향"] = (f"평균이 높을수록 '{scored[-1][0]}' 쪽이고 낮을수록 '{scored[0][0]}' 쪽이다. "
                                   "높은 점수가 긍정을 뜻하지 않는 문항이 있으니 이 방향대로 말한다.")
            out["집단_수"] = len(p["groups"])
            out["집단_평균_높낮이_상관"] = r2(s["order_corr"])
            out["집단_평균_벌어짐_예측"] = r2(s["spread_predicted"])
            out["집단_평균_벌어짐_실측"] = r2(s["spread_actual"])
            out["집단_순서"] = self._order(p["groups"], lambda g: g["predicted_mean"], lambda g: g["actual_mean"], "평균이")
        elif kind == "이분형":
            out["문항"]["비율_기준_보기"] = q["options"][0]
            out["집단_수"] = len(p["groups"])
            out["집단_순서"] = self._order(p["groups"], lambda g: g["predicted"][0], lambda g: g["actual"][0],
                                      f"'{q['options'][0]}' 비율이")
            out["집단_비율_높낮이_상관"] = r2(s["order_corr"])
            out["집단_비율_벌어짐_예측_퍼센트포인트"] = pct(s["spread_predicted"])
            out["집단_비율_벌어짐_실측_퍼센트포인트"] = pct(s["spread_actual"])

        rows = []
        for g in p["groups"]:
            row = {"집단": g["group"], "응답자수": g["n"], "표본_적음": bool(g["n"] and g["n"] <= SMALL_SAMPLE),
                   "학습에서_뺀_집단": g["held_out"]}
            if kind == "순서형":
                # 평균의 차이와 분포의 오차는 다른 값이다. 문장에서 섞이지 않게 둘 다 이름을 붙여 준다.
                row["예측_평균"] = r2(g["predicted_mean"])
                row["실측_평균"] = r2(g["actual_mean"])
                row["평균_차이_예측_빼기_실측"] = r2(g["predicted_mean"] - g["actual_mean"])
                # 방향을 틀리게 말하지 않도록 문장으로도 준다 (1점이 '매우 좋다'인 문항이 있다)
                row["평균_비교"] = self._mean_phrase(g["predicted_mean"] - g["actual_mean"], scored)
            elif kind == "이분형":
                row[f"예측_'{q['options'][0]}'_비율_퍼센트"] = pct(g["predicted"][0])
                row[f"실측_'{q['options'][0]}'_비율_퍼센트"] = pct(g["actual"][0])
                row["비율_차이_예측_빼기_실측_퍼센트포인트"] = pct(g["predicted"][0] - g["actual"][0])
            # 지난 조사(2023·2024년)의 실제 값. 예측의 근거가 아니라 참고로 견줄 값이다
            if g["history"]:
                years = {f"{h['year']}년": h for h in g["history"]}
                if kind == "순서형":
                    row["지난_조사_평균"] = {y: r2(h["mean"]) for y, h in years.items()}
                elif kind == "이분형":
                    row[f"지난_조사_'{q['options'][0]}'_비율_퍼센트"] = {y: pct(h["dist"][0]) for y, h in years.items()}
                else:
                    row["지난_조사_분포_퍼센트"] = {y: [pct(v) for v in h["dist"]] for y, h in years.items()}
            row["분포_오차"] = r4(g["error"])
            row["분포_오차_읽기"] = read(g["error"])
            if g["reference"]:
                row["전체학습_어댑터_오차"] = r4(g["reference"]["error"])
                row["전체학습_어댑터_오차_읽기"] = read(g["reference"]["error"])
            # 화면의 막대와 같은 값 (퍼센트, 소수 첫째 자리)
            row["예측_분포_퍼센트"] = [pct(v) for v in g["predicted"]]
            row["실측_분포_퍼센트"] = [pct(v) for v in g["actual"]]
            rows.append(row)
        out["집단별"] = rows
        return out

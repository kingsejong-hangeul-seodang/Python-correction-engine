"""설명 문장(feedback_templates.explanations)과 조사 고르기(core/hangul), /grade의 실패 대비."""

import pytest

from app import pipeline
from app.core import hangul
from app.schemas import CellError, GradeRequest, GradeResponse, Locale, Stage
from app.services import feedback_templates, spacing_align
from app.services.aggregate import aggregate
from app.services.recognizer import Candidate, CellKind, Recognition
from tests.helpers import STAGES, assume_target_written, client, load_fixture, load_request
from tests.test_aggregate import _inputs


def _result(stage: str):
    req, _, recognitions, strokes = _inputs(stage)
    return req, aggregate(req, recognitions, spacing_align.align(req.target, req.stage, recognitions), strokes)


# ----------------------------------------------------------------- 피그마 예시


@pytest.mark.parametrize("stage", STAGES)
def test_explanations_match_figma_example(stage):
    """피그마 예시와 같은 곳·같은 강조. 획순 문장만 아직 간단한 문장이라 text는 글자·띄어쓰기만 비교."""
    req, result = _result(stage)
    got = feedback_templates.explanations(req, result)
    want = GradeResponse.model_validate(load_fixture(f"grade_response_{stage}.json")).explanations
    assert [e.model_copy(update={"text": ""}) for e in got] == [e.model_copy(update={"text": ""}) for e in want]
    for g, w in zip(got, want, strict=True):
        if g.kind != "stroke":
            assert g.text == w.text
    if stage == "beginner":
        assert got[0].text == "다의 ㄷ은 쓰는 순서가 달라요."


# ----------------------------------------------------------------- 고수: 여러 경우


def _advanced(target: str, written: str, locale: Locale = Locale.KO, also: dict[int, str] | None = None):
    """written: 칸마다 쓴 글자 ('_' = 빈 칸). 쓴 글자를 그대로 인식했다고 본다.

    also: {칸: 글자} 그 칸은 이 글자를 1순위로, 쓴 글자를 2순위 후보로 인식 (비슷한 글자로 본 경우).
    고수 요청은 칸이 정답 길이 이상이어야 해서 뒤를 빈 칸으로 채운다 (다 쓴 뒤 빈 칸은 무시됨).
    """
    also = also or {}
    written += "_" * max(0, len(target) - len(written))
    data = load_request("advanced")
    data.update(target=target, locale=locale.value)
    cell = data["cells"][0]
    data["cells"] = [
        {**cell, "index": i, "strokes": [] if ch == "_" else cell["strokes"]} for i, ch in enumerate(written)
    ]
    req = GradeRequest.model_validate(data)
    recs = [
        Recognition(cell_index=i, kind=CellKind.EMPTY, candidates=[])
        if ch == "_"
        else Recognition(
            cell_index=i,
            kind=CellKind.CHAR,
            candidates=[Candidate(also[i], 0.95), Candidate(ch, 0.9)] if i in also else [Candidate(ch, 0.95)],
        )
        for i, ch in enumerate(written)
    ]
    result = aggregate(req, recs, spacing_align.align(req.target, Stage.ADVANCED, recs), {})
    return feedback_templates.explanations(req, result)


def texts(lines):
    return [e.text for e in lines]


def test_missing_spaces_in_a_row_become_one_line():
    assert texts(_advanced("나 너 좋아", "나너좋아")) == ["나 너 좋아로 띄어 써요."]


def test_extra_space_inside_a_word():
    lines = _advanced("좋아하냐", "좋아_하냐")
    assert texts(lines) == ["좋아하냐로 붙여 써요."]
    assert lines[0].cell_indexes == [0, 1, 2, 3, 4]


def test_double_space():
    assert texts(_advanced("나 밥", "나__밥")) == ["나 밥으로 한 칸만 띄어 써요."]


def test_wrong_and_missing_and_extra_chars():
    assert texts(_advanced("밥 먹어", "밤_먹어")) == ["밥이라고 써야 해요."]
    assert texts(_advanced("가나다", "가다")) == ["가나다라고 써야 해요."]
    assert texts(_advanced("가나", "가라나")) == ["가나라고 써야 해요."]


def test_sentence_does_not_say_what_the_engine_read():
    """인식이 틀리면 쓰지도 않은 글을 썼다고 하게 되니(말하지 → '학지지라고 쓰셨는데'), 문장엔 맞는 답만 넣는다.
    엔진이 읽은 글은 wrong 필드로만 준다."""
    [line] = _advanced("밥 먹어", "밤_먹어")
    assert "밤" not in line.text and line.wrong == "밤" and line.right == "밥"
    [line] = _advanced("나 너", "나너")
    assert "나너" not in line.text and line.wrong == "나너" and line.right == "나 너"


def test_char_and_spacing_lines_in_sentence_order():
    assert texts(_advanced("나 너 밥", "나너_밤")) == [
        "나 너로 띄어 써요.",
        "밥이라고 써야 해요.",
    ]


def test_chars_accepted_as_correct_are_shown_as_the_target_char():
    """보를 포로, 고를 교로 1순위 인식했어도 정답 글자로 인정했으면 설명에는 보고로 나온다 (웹 패드에서 찾은 경우)."""
    [line] = _advanced("보고 싶어", "보고싶어", also={0: "포", 1: "교"})
    assert line.wrong == "보고싶어"


def test_all_correct_has_no_lines():
    assert _advanced("나 너", "나_너") == []


def test_english():
    assert texts(_advanced("나 너", "나너", Locale.EN)) == ["Write it as 나 너 with a space."]


# ----------------------------------------------------------------- 획순 문장


def test_stroke_lines_for_each_error_kind():
    req, result = _result("beginner")
    cases = {
        "DIRECTION": "다의 ㄷ은 쓰는 방향이 거꾸로예요.",
        "MISSING": "다의 ㄷ에 빠진 획이 있어요.",
        "EXTRA": "다에 더 쓴 획이 있어요.",
    }
    for kind, text in cases.items():
        jamo = None if kind == "EXTRA" else "ㄷ"
        cells = [
            c.model_copy(update={"errors": [CellError(type=kind, jamo=jamo)]}) if c.index == 1 else c
            for c in result.cells
        ]
        got = feedback_templates.explanations(req, result.__class__(**{**result.__dict__, "cells": cells}))
        assert texts(got) == [text]


# ----------------------------------------------------------------- 조사


def test_particles_follow_batchim():
    assert [hangul.last_jong(w) for w in ("바다", "밥", "물", "ㄷ", "ㅏ", "좋아하냐?", "?")] == [
        "",
        "ㅂ",
        "ㄹ",
        "ㄷ",
        "",
        "",
        "",
    ]
    assert hangul.decompose("닭") == hangul.Syllable("ㄷ", "ㅏ", "ㄺ")
    assert feedback_templates._euro("물") == "로" and feedback_templates._euro("밥") == "으로"


# ----------------------------------------------------------------- 실패해도 /grade는 돌아감


def test_grade_still_answers_when_feedback_breaks(monkeypatch):
    def boom(*_):
        raise RuntimeError("설명 문장 버그")

    monkeypatch.setattr(feedback_templates, "explanations", boom)
    monkeypatch.setattr(feedback_templates, "sejong_message", boom)
    r = client.post("/grade", json=load_request("advanced"))
    assert r.status_code == 200
    body = r.json()
    assert body["explanations"] == []
    assert body["sejong"]["text"] == pipeline._FALLBACK_SEJONG["ko"].text
    assert body["alignment"]  # 판정 결과는 그대로


# ----------------------------------------------------------------- LLM 말풍선 (진짜 Gemini는 부르지 않음)


def _grade_with_llm(monkeypatch, answer, key="test-key"):
    """Gemini 대신 answer를 돌려주게 바꾸고 고수 예시를 판정 (answer가 예외면 그 예외를 낸다)."""
    from app import config
    from app.services import llm_feedback

    def fake_ask(prompt):
        fake_ask.prompt = prompt
        if isinstance(answer, Exception):
            raise answer
        return answer

    fake_ask.prompt = None
    assume_target_written(monkeypatch)  # 예시 획은 가짜라 글자 인식은 정답 글자를 썼다고 가정
    monkeypatch.setattr(config, "GEMINI_API_KEY", key)
    monkeypatch.setattr(llm_feedback, "_ask", fake_ask)
    r = client.post("/grade", json=load_request("advanced"))
    assert r.status_code == 200
    return r.json()["sejong"], fake_ask.prompt


def test_slow_llm_is_not_waited_for(monkeypatch):
    """LLM_TIMEOUT_MS가 지나면 답을 기다리지 않고 바로 템플릿 (Gemini 서버 최소 제한 10초와 상관없이)."""
    import time

    from app import config
    from app.services.llm_feedback import _Bubble

    def slow_answer():
        time.sleep(1)
        return _Bubble(text="늦은 답", sub_text="늦은 답")

    from app.services import llm_feedback

    monkeypatch.setattr(config, "LLM_TIMEOUT_MS", 50)
    monkeypatch.setattr(llm_feedback, "_ask", lambda prompt: slow_answer())
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    assume_target_written(monkeypatch)
    start = time.time()
    sejong = client.post("/grade", json=load_request("advanced")).json()["sejong"]
    assert sejong["source"] == "template"
    assert time.time() - start < 0.9  # 1초짜리 답을 기다리지 않음


def test_queued_llm_call_is_cancelled_after_timeout(monkeypatch):
    """Gemini가 밀려 줄 서 있던 호출은 시간이 지나면 취소한다 (아무도 안 볼 답에 사용량을 쓰지 않게)."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from app import config
    from app.services import llm_feedback

    calls = []
    release = Event()
    busy = ThreadPoolExecutor(max_workers=1)
    busy.submit(release.wait, 5)  # 일꾼 하나가 이미 다른 요청으로 바쁨 (release할 때까지)
    monkeypatch.setattr(llm_feedback, "_pool", busy)
    monkeypatch.setattr(llm_feedback, "_ask", lambda prompt: calls.append(prompt))
    monkeypatch.setattr(config, "LLM_TIMEOUT_MS", 50)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    assume_target_written(monkeypatch)
    sejong = client.post("/grade", json=load_request("advanced")).json()["sejong"]
    release.set()
    busy.shutdown(wait=True)
    assert sejong["source"] == "template"
    assert calls == []  # 줄 서 있던 호출은 일꾼이 비어도 실행되지 않음


def test_gemini_client_timeout_is_at_least_server_minimum(monkeypatch):
    """Gemini 서버는 10초보다 짧은 제한을 400으로 거절한다. 클라이언트 제한은 늘 10초 이상."""
    from app import config
    from app.services import llm_feedback

    monkeypatch.setattr(config, "LLM_TIMEOUT_MS", 3000)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(llm_feedback, "_client", None)
    c = llm_feedback._gemini()
    monkeypatch.setattr(llm_feedback, "_client", None)
    assert c._api_client._http_options.timeout >= llm_feedback.SERVER_MIN_TIMEOUT_MS


def test_llm_bubble_is_used_when_it_answers(monkeypatch):
    from app.services.llm_feedback import _Bubble

    sejong, prompt = _grade_with_llm(
        monkeypatch, _Bubble(text="거의 다 왔구나!", sub_text="나와 너 사이를 한 칸 띄어 보자.")
    )
    assert sejong == {
        "text": "거의 다 왔구나!",
        "subText": "나와 너 사이를 한 칸 띄어 보자.",
        "expression": "regret",
        "source": "llm",
    }
    # 고수는 답을 숨기는 단계라 정답 문장·띄어쓰기 설명은 보내지 않고 개수만 보낸다
    assert "나 너 좋아하냐?" not in prompt and "나 너로 띄어 써요." not in prompt
    assert "Hidden mistakes" in prompt and "1 spacing mistakes" in prompt


@pytest.mark.parametrize(
    "answer",
    [TimeoutError("시간 초과"), None, "bubble-empty", "bubble-too-long"],
    ids=["timeout", "bad-format", "empty", "too-long"],
)
def test_llm_failure_falls_back_to_template(monkeypatch, answer):
    from app.services.llm_feedback import _Bubble

    answer = {
        "bubble-empty": _Bubble(text=" ", sub_text="x"),
        "bubble-too-long": _Bubble(text="가" * 100, sub_text="x"),
    }.get(answer, answer)
    sejong, _ = _grade_with_llm(monkeypatch, answer)
    assert sejong["source"] == "template"


def test_no_key_means_no_llm_call(monkeypatch):
    sejong, prompt = _grade_with_llm(monkeypatch, AssertionError("부르면 안 됨"), key="")
    assert sejong["source"] == "template" and prompt is None


def test_no_mistakes_to_explain_uses_template_without_llm(monkeypatch):
    """글자·띄어쓰기가 맞고 설명할 틀린 곳이 없으면 LLM을 부르지 않는다."""
    data = load_request("advanced")
    data["target"] = "나너 좋아하냐?"  # 예시 손글씨(나너_좋아하냐?)가 그대로 정답
    from app import config
    from app.services import llm_feedback

    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    assume_target_written(monkeypatch)  # 예시 획은 가짜라 글자 인식은 정답 글자를 썼다고 가정
    monkeypatch.setattr(pipeline, "_check_strokes", lambda req, alignment: {})  # 예시 획은 가짜라 획순 판정은 뺀다
    monkeypatch.setattr(llm_feedback, "_ask", lambda prompt: pytest.fail("다 맞으면 LLM을 부르지 않음"))
    body = client.post("/grade", json=data).json()
    assert body["sejong"]["source"] == "template" and body["explanations"] == []

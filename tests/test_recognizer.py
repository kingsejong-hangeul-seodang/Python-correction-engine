"""services/recognizer.py: 칸별 글자 인식.

정답 획과 비교하는 테스트는 정답 획 사전이 있어야 해서, 없으면(CI) 건너뛴다.
빈 칸·점 칸·문장부호(? !)·헷갈리는 글자 목록은 사전 없이 확인한다.
"""

import numpy as np
import pytest

from app import pipeline
from app.core import reference
from app.schemas import Canvas, Cell, Stroke
from app.services.recognizer import CellKind, confusable_chars, recognize

CANVAS = Canvas(w=300, h=200)  # 가로세로가 다른 칸에서도 0~1 정규화가 맞는지 보려고 일부러 다르게

needs_data = pytest.mark.skipif(
    not pipeline.reference_available(), reason="정답 획 사전 없음 (python -m app.core.stroke_vectorizer.compose --all)"
)


def cell_of(strokes_points, index: int = 0) -> Cell:
    """0~1 점 목록들 → 칸 하나 (픽셀, 10ms 간격)."""
    t = 0.0
    strokes = []
    for pts in strokes_points:
        points = []
        for x, y in pts:
            points.append((x * CANVAS.w, y * CANVAS.h, t, 0.5))
            t += 10
        strokes.append(Stroke(points=points))
    return Cell(index=index, strokes=strokes)


def reference_points(char: str):
    """정답 획의 점들 (0~1, 쓰는 순서)."""
    return [s.points for s in reference.get_reference(char)]


def handwritten(char: str, seed: int = 0):
    """정답 획을 사람 손글씨처럼 흔든 것: 조금 작게·기울여 쓰고, 획마다 위치가 어긋나고 휘고 떨린다."""
    rng = np.random.default_rng(seed)
    th, shear = np.deg2rad(4), 0.08
    affine = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.array([[0.85, shear], [0, 0.8]])
    out = []
    for pts in reference_points(char):
        p = np.asarray(pts) + rng.normal(0, 0.02, 2)
        p = p + np.outer(np.sin(np.linspace(0, np.pi, len(p))), rng.normal(0, 0.012, 2))
        p = p + rng.normal(0, 0.003, p.shape)
        out.append((p - 0.5) @ affine.T + [0.53, 0.52])
    return out


# ---------------- 사전 없이 ----------------


def test_empty_cell():
    rec = recognize(Cell(index=3, strokes=[]), CANVAS, ["가"])
    assert (rec.cell_index, rec.kind, rec.candidates) == (3, CellKind.EMPTY, [])
    assert rec.accepts(" ") and not rec.accepts("가")


def test_small_dot_is_a_period_when_the_target_has_one():
    rec = recognize(cell_of([[(0.2, 0.8), (0.21, 0.81)]]), CANVAS, ["다", "."])
    assert rec.kind == CellKind.MARK
    assert rec.top is not None and rec.top.char == "."
    assert rec.accepts(".")


def test_short_tail_scores_comma_higher_than_period():
    rec = recognize(cell_of([[(0.2, 0.75), (0.17, 0.9)]]), CANVAS, [".", ","])
    assert rec.kind == CellKind.MARK
    assert [c.char for c in rec.candidates] == [",", "."]


def test_dot_without_punctuation_in_target_has_no_candidates():
    """정답에 . , 가 없고 어떤 글자와도 닮지 않은 점 → 후보 없음 → 줄 맞춤이 '실수로 찍은 점'으로 본다."""
    rec = recognize(cell_of([[(0.5, 0.5)]]), CANVAS, ["?", "!"])
    assert rec.kind == CellKind.MARK and rec.candidates == []


@needs_data
def test_dot_is_not_read_as_a_letter():
    rec = recognize(cell_of([[(0.5, 0.5)]]), CANVAS, ["가"])
    assert rec.kind == CellKind.MARK and rec.candidates == []


@needs_data
@pytest.mark.parametrize("char", ["ㅡ", "ㅣ", "고"])
def test_small_letter_is_still_a_letter(char):
    """칸에 아주 작게 써도(칸의 1/5) 정답에 . , 가 없으면 점이 아니라 글자로 본다."""
    small = [[(0.5 + (x - 0.5) * 0.2, 0.5 + (y - 0.5) * 0.2) for x, y in s] for s in handwritten(char, seed=1)]
    rec = recognize(cell_of(small), CANVAS, [char])
    assert rec.kind == CellKind.CHAR and rec.accepts(char)


def test_question_and_exclamation_marks_without_reference_data():
    question = [[(0.36, 0.3), (0.42, 0.18), (0.52, 0.15), (0.62, 0.22), (0.63, 0.32), (0.52, 0.45), (0.5, 0.6)]]
    question.append([(0.5, 0.8)])
    rec = recognize(cell_of(question), CANVAS, ["?", "!"])
    assert rec.kind == CellKind.CHAR and rec.top is not None and rec.top.char == "?"
    assert rec.accepts("?") and not rec.accepts("!")

    rec = recognize(cell_of([[(0.48, 0.12), (0.5, 0.6)], [(0.5, 0.82)]]), CANVAS, ["?", "!"])
    assert rec.top is not None and rec.top.char == "!"
    assert rec.accepts("!") and not rec.accepts("?")


@pytest.mark.parametrize(
    "char, includes",
    [
        ("다", {"타", "따", "더", "대", "닥", "단"}),  # 초성·중성, 받침 붙이기
        ("싶", {"십", "시"}),  # 받침 비슷한 자음, 받침 빠뜨림
        ("닭", {"달", "닥", "다"}),  # 겹받침 한쪽, 받침 빠뜨림
        ("달", {"닭", "닮", "닳"}),  # 그 자음이 든 겹받침
        ("눈", {"눙", "눅", "눗"}),  # 흔한 받침으로 바꿔 씀
        ("ㄱ", {"ㅋ", "ㄲ"}),  # 자모 단독
        ("ㅏ", {"ㅓ", "ㅑ", "ㅐ"}),
    ],
)
def test_confusable_chars(char, includes):
    out = confusable_chars(char)
    assert includes <= set(out)
    assert char not in out and len(out) == len(set(out))


def test_confusable_chars_of_non_hangul_is_empty():
    assert confusable_chars("?") == [] and confusable_chars(".") == []


@pytest.mark.parametrize("a, b", [("다", "타"), ("다", "더"), ("싶", "십"), ("바", "파"), ("고", "구"), ("닭", "달")])
def test_confusable_chars_go_both_ways(a, b):
    """다를 쓰고 정답이 타여도, 타를 쓰고 정답이 다여도 서로 후보에 들어가야 다른 글자를 잡는다."""
    assert b in confusable_chars(a) and a in confusable_chars(b)


# ---------------- 정답 획 사전으로 ----------------


@needs_data
@pytest.mark.parametrize("char", ["가", "다", "싶", "닭", "좋", "ㄱ", "ㅏ"])
def test_writing_like_the_reference_is_recognized(char):
    rec = recognize(cell_of(reference_points(char)), CANVAS, [char])
    assert rec.kind == CellKind.CHAR
    assert rec.top is not None and rec.top.char == char and rec.top.score > 0.95
    assert rec.accepts(char)


@needs_data
@pytest.mark.parametrize("char", ["바", "다", "보", "고", "싶", "었", "어", "나", "너", "좋", "아", "하", "냐"])
def test_messy_handwriting_is_still_accepted(char):
    """기울이고 작게 쓰고 획이 조금씩 어긋나도 맞게 쓴 것으로 인정한다 (학습자에게 유리하게)."""
    rec = recognize(cell_of(handwritten(char)), CANVAS, [char])
    assert rec.accepts(char), rec.candidates


@needs_data
@pytest.mark.parametrize(
    "written, target",
    [
        ("십", "싶"),  # 중수 예시: 싶 → 십
        ("싶", "십"),
        ("각", "가"),  # 받침을 더 씀
        ("가", "각"),  # 받침을 빠뜨림
        ("달", "닭"),  # 겹받침 한쪽만
        ("바", "파"),  # 초성
        ("고", "구"),  # 중성
    ],
)
def test_wrong_char_is_not_accepted(written, target):
    rec = recognize(cell_of(handwritten(written)), CANVAS, [target])
    assert rec.top is not None and rec.top.char == written, rec.candidates
    assert not rec.accepts(target)


@needs_data
@pytest.mark.parametrize(
    "written, target",
    [("타", "다"), ("더", "다"), ("포", "보"), ("보", "포"), ("교", "고"), ("여", "어"), ("아", "어"), ("파", "바")],
)
def test_close_wrong_char_is_not_accepted(written, target):
    """획 하나·모음 방향만 다른 글자: 그림 점수 차이는 작지만,
    획 비교로 다시 골라 쓴 글자를 1순위로 알아보고 인정하지 않는다."""
    rec = recognize(cell_of(handwritten(written)), CANVAS, [target])
    assert rec.by_strokes
    assert rec.top is not None and rec.top.char == written, rec.candidates
    assert not rec.accepts(target)


@needs_data
@pytest.mark.parametrize(
    "written, target",
    [("눙", "눈"), ("눈", "눙"), ("눅", "눈"), ("눈", "눅"), ("농", "녹"), ("강", "각"), ("각", "간"), ("산", "상")],
)
def test_wrong_final_consonant_is_not_accepted(written, target):
    """받침만 다른 글자 (중수에서 '눈이'를 '눙이'로 썼는데 맞다고 나온 일): 받침은 작아 그림이 거의 같아서,
    흔한 받침끼리는 후보에 넣어 획 비교로 가른다."""
    rec = recognize(cell_of(handwritten(written)), CANVAS, [target])
    assert rec.top is not None and rec.top.char == written, rec.candidates
    assert not rec.accepts(target)


@needs_data
def test_narrow_handwriting_is_still_accepted():
    """손글씨처럼 좁고 길게 쓴 글자: 그림 비교는 비율이 달라 다른 글자를 1순위로 고르기 쉽지만,
    획 비교로 정답을 고른다."""
    for char in ["보", "고", "바", "어"]:
        narrow = [[(0.5 + (x - 0.5) * 0.6, 0.5 + (y - 0.5) * 1.1) for x, y in s] for s in handwritten(char, seed=2)]
        rec = recognize(cell_of(narrow), CANVAS, [char])
        assert rec.accepts(char), (char, rec.candidates)


def swapped(strokes, i: int):
    """i번째와 i+1번째 획의 쓰는 순서를 맞바꾼 것 (모양은 그대로, 획순만 틀림)."""
    out = list(strokes)
    out[i], out[i + 1] = out[i + 1], out[i]
    return out


@needs_data
@pytest.mark.parametrize("char, i", [("에", 1), ("어", 1), ("가", 1), ("다", 2), ("서", 2), ("않", 1)])
def test_right_char_in_wrong_stroke_order_is_still_accepted(char, i):
    """맞는 글자를 획순만 틀리게 쓴 칸 (새벽 '에'가 '글자가 달라요'로 나온 일): 획 비교는 획순 오류도 세서
    다른 글자가 1순위가 되지만, 모양만 다시 비교해 정답 글자로 인정한다. 획순은 획 판정이 따로 지적한다."""
    rec = recognize(cell_of(swapped(handwritten(char), i)), CANVAS, [char])
    assert rec.accepts(char), rec.candidates


@needs_data
@pytest.mark.parametrize("written, target", [("눙", "눈"), ("각", "가"), ("타", "다"), ("십", "싶")])
def test_wrong_char_in_wrong_stroke_order_is_not_accepted(written, target):
    """다른 글자를 획순까지 틀리게 쓴 칸은 모양만 다시 비교해도 인정하지 않는다."""
    rec = recognize(cell_of(swapped(handwritten(written), 0)), CANVAS, [target])
    assert not rec.accepts(target), rec.candidates


@needs_data
def test_scribble_is_not_accepted():
    rng = np.random.default_rng(1)
    for _ in range(20):
        scribble = [rng.uniform(0.1, 0.9, (rng.integers(2, 5), 2)) for _ in range(rng.integers(3, 7))]
        rec = recognize(cell_of(scribble), CANVAS, ["가"])
        assert not rec.accepts("가"), rec.candidates


@needs_data
def test_advanced_cell_finds_its_char_among_the_whole_sentence():
    """고수: 정답 문장의 글자 전부가 후보. 쓴 글자가 1순위이고 다른 정답 글자보다 점수가 높다."""
    sentence = ["나", "너", "좋", "아", "하", "냐", "?"]
    rec = recognize(cell_of(handwritten("좋")), CANVAS, sentence)
    assert rec.top is not None and rec.top.char == "좋"
    assert rec.accepts("좋")
    assert all(rec.score_of("좋") > rec.score_of(c) for c in sentence if c != "좋")
    assert len(rec.candidates) <= 5
    if not rec.by_strokes:  # 획 비교로 다시 골랐으면 후보는 획 비교 순 (점수 순이 아닐 수 있다)
        assert [c.score for c in rec.candidates] == sorted((c.score for c in rec.candidates), reverse=True)

# Python-correction-engine

킹세종 한글서당 손글씨 교정엔진

원고지 칸마다 쓴 획 좌표를 받아 글자 → 띄어쓰기 → 획순 순서로 판정하고, 틀린 곳을 설명하는 문장과 킹세종 말풍선까지 만들어 돌려줍니다.

```
FE (iPad Safari) ──▶ Spring Boot ──▶ 교정엔진 (FastAPI)   ← 이 레포
```

- 학습 모델 없이 정답 획과의 기하학적 비교로 판정하는 방식으로 이에 대한 보충으로 상용 AI 모델 사용.
- 한글 11,172음절 + 자모 단독 51자를 지원.

## 기술 스택

- Python 3.12, FastAPI, Pydantic
- NumPy, SciPy (좌표 연산, 헝가리안 알고리즘)
- fontTools, scikit-image (폰트 → 정답 획 데이터)
- Gemini (선택: 글자 인식 2차 읽기, 킹세종 말풍선)

## 로컬 실행

### 1. 준비물

- Python 3.12
- 정답 폰트 `DONGGUK-UNIVERSITY.ttf`(동국체)를 `data/fonts/`에 넣기 (레포에 없음)

### 2. 엔진 실행

```bash
python -m venv .venv
.venv/Scripts/activate               # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m app.core.stroke_vectorizer.extract --hook-len 22   # 폰트 → 조합 재료
python -m app.core.stroke_vectorizer.compose --all           # 조합 재료 → 정답 획 사전
uvicorn app.main:app --reload                                # http://localhost:8000/docs
```

정답 획 사전이 없어도 서버는 뜨지만, 글자 인식과 획순 판정은 건너뜁니다.

### 3. 테스트

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && mypy && pytest
```

push·PR마다 GitHub Actions가 같은 검사를 돌립니다.

### 선택 환경 변수

| 이름 | 기본값 | 설명 |
| --- | --- | --- |
| `GEMINI_API_KEY` | 없음 | 있으면 2차 읽기·말풍선에 Gemini 사용. 없으면 엔진 인식 + 템플릿 말풍선 |
| `LLM_READ` | `on` | `off`면 2차 읽기 끔 (켜면 애매한 칸의 손글씨 그림이 Google로 전송) |

나머지(모델, 시간 제한, 엔진 버전)는 [`app/config.py`](app/config.py)에 있습니다.

## API

| 주소 | 설명 |
| --- | --- |
| `POST /grade` | 원고지 칸별 획 → 칸별 판정, 설명 문장, 킹세종 말풍선 |
| `GET /reference/{글자}` | 글자 하나의 정답 획 (가이드, 리플레이용) |
| `GET /health` | 헬스체크 |

요청·응답 형식은 [`app/schemas.py`](app/schemas.py), 백엔드용 JSON Schema는 [`docs/schema/`](docs/schema), 예시는 `tests/fixtures/`에 있습니다.

## 판정 흐름

```
요청
 ├─① recognize      칸마다 무슨 글자를 썼나       (+ 애매한 칸만 Gemini 2차 읽기)
 ├─② align          정답 문장과 칸 줄 맞춤         → 띄어쓰기 오류
 ├─③ check_strokes  글자가 맞은 칸만 획 판정       → 획순·방향·균형 오류
 ├─④ aggregate      결과 묶기                     → 칸 색, 어절 결과, correct·perfect
 ├─⑤ explanations   '이렇게 고쳐요' 문장
 └─⑥ sejong_line    킹세종 말풍선 (Gemini, 실패 시 템플릿)
응답
```

### ① 글자 인식 — 무슨 글자를 썼나

정답 문장을 알고 있으므로, 모든 글자가 아니라 정답 글자와 그와 헷갈리는 글자 중에서 고릅니다.

| 순서 | 하는 일 | 왜 |
| --- | --- | --- |
| 1. 칸 종류 | 획 없음 → 빈 칸, 작은 자국 → 점(`.` `,`), 나머지 → 글자 | 빈 칸은 띄어쓰기, 점은 문장부호 후보 |
| 2. 후보 모으기 | 정답 글자 + 헷갈리는 글자 (다 → 타·따·더, 닭 → 달·닥) | 비교할 후보를 의미 있는 글자로 좁힘 |
| 3. 그림 비교 | 64×64 그림으로 그려 가로·세로·대각선 방향별 겹침으로 점수 → 상위 5개 | 쓴 위치·크기·획순과 상관없이 모양만 비교 |
| 4. 획 비교 | 그림 상위 3개 + 근처 정답 글자를 획 짝짓기로 다시 줄 세움. 받침 ㄱ·ㄴ·ㅇ은 마지막 획 모양으로 가름 | 좁고 길게 쓴 '보'를 '포'로, '눙'을 '눈'으로 읽는 실수 교정 |
| 5. 모양만 재비교 | 1순위가 정답이 아니면 획순·방향을 빼고 다시 비교 | 획순만 틀린 맞는 글자가 '글자가 달라요'가 되지 않게 |
| 6. Gemini 2차 읽기 | 그래도 애매한 칸(최대 10칸)을 그림으로 모아 한 번만 호출. 정답은 알려 주지 않음 | 흘려 쓰거나 획을 이어 쓴 글씨 보완 |

- 2차 읽기는 Gemini가 정답 글자로 읽고, 그 글자가 엔진 후보 5개 안에 있을 때만 인정합니다.
- Gemini가 다르게 읽어도 엔진이 맞다고 본 칸은 바꾸지 않습니다. 키가 없거나 시간 초과·실패면 엔진 결과를 그대로 씁니다.

### ② 띄어쓰기 — 칸과 정답 문장 줄 맞춤

| 단계 | 방식 |
| --- | --- |
| 초보·중수 | 칸 i번 ↔ 정답의 i번째 글자 (1:1). 띄어쓰기 판정 없음 |
| 고수 | 띄어쓰기를 알려 주지 않으므로, 편집 거리로 쓴 칸과 정답 문장을 맞춤. 비용 = 1 − (그 칸이 정답 글자일 점수) |

고수에서는 빈 칸은 띄어쓰기 자리에만, 글자 칸은 글자 자리에만 맞춘 뒤 남는 곳을 오류로 봅니다.

| 오류 | 언제 |
| --- | --- |
| `MISSING_SPACE` | 띄어쓰기 자리에 빈 칸이 없음 (붙여 씀) |
| `EXTRA_SPACE` / `DOUBLE_SPACE` | 정답에 없는 빈 칸 / 띄어쓰기 자리에 빈 칸 2개 |
| `MISSING_CHAR` / `EXTRA_CHAR` | 빠뜨린 글자 / 더 쓴 글자 |
| `CHAR_MISMATCH` | 글자 자리에 다른 글자 |

- 정답을 다 쓴 뒤 남은 빈 칸과 실수로 찍은 점은 무시합니다.

### ③ 획 판정 — 순서대로 바르게 썼나

글자를 맞게 쓴 한글 칸만 검사합니다 (Nguyen et al., 2019, Pattern Recognition Letters 121 참고).

1. 맞추기: 학습자 획과 정답 획을 0~1 좌표로 바꾸고, 획마다 32점으로 다시 찍습니다.
2. 짝 비용: 학습자 획 × 정답 획마다 `비용 = 0.5 × SCF 차이 + 0.5 × 32점 평균 거리`를 계산합니다. SCF는 획의 시작점·끝점에서 본 글자 전체 점 분포(8×8 격자)입니다. 획을 뒤집은 방향으로도 계산합니다.
3. 짝짓기: 헝가리안 알고리즘으로 비용 합이 가장 작은 1:1 짝을 찾고, 비용이 0.45보다 큰 짝은 끊습니다.
4. 오류 구분:

| 오류 | 기준 |
| --- | --- |
| `EXTRA` | 짝이 없는 학습자 획 (더 씀) |
| `MISSING` | 짝이 없는 정답 획 (빠뜨림) |
| `DIRECTION` | 뒤집은 방향의 비용이 더 작음 (거꾸로 씀) |
| `ORDER` | 짝 번호를 쓴 순서대로 놓았을 때 가장 긴 증가 순서(LIS)에 못 든 획 |
| `BALANCE` | 글자 전체 또는 자모의 크기·위치가 기준을 벗어남. 개인차를 고려해 통과 여부에는 반영하지 않음 |

- ㅈ·ㅊ·ㅎ은 손글씨에서 흔한 쓰는 법(꼭지를 가로로, 두 획을 이어서)도 정답으로 인정합니다.
- 기준 숫자와 자세한 방법은 [docs/stroke_check.md](docs/stroke_check.md)에 있습니다.

## 폴더 구조

```
app/
├── main.py                    # FastAPI 엔드포인트
├── config.py                  # 환경 변수 설정
├── errors.py                  # 오류 응답
├── schemas.py                 # 요청/응답 모델
├── pipeline.py                # 판정 흐름 ①~⑥: 인식 → 줄 맞춤 → 획 판정 → 결과 종합 → 피드백
├── core/
│   ├── hangul.py              # 음절 분해/조합, 겹받침, 음절 구조 유형
│   ├── reference.py           # 정답 획 사전 읽기: get_reference
│   └── stroke_vectorizer/     # 폰트 → 정답 획 데이터 만들기
│       ├── extract.py         # 폰트 → 조합 재료
│       ├── compose.py         # 재료로 정답 획 조립, --all → 정답 획 사전
│       ├── editor.py/.html    # 수동 조정 편집기
│       └── jamo_templates.py  # 획순 템플릿, 자모 구성, 글자 집합
└── services/
    ├── recognizer.py          # ① 칸별 글자 인식
    ├── gemini_reader.py       # ① 2차 읽기: 애매한 칸만 Gemini에게 그림으로
    ├── spacing_align.py       # ② 문장 줄 맞춤, 띄어쓰기 판정
    ├── stroke_checker.py      # ③ 획 수·획순·방향 (SCF + 헝가리안)
    ├── stroke_balance.py      # ③ 글자·자모 크기와 위치
    ├── aggregate.py           # ④ 단계별 결과 묶기
    ├── feedback_templates.py  # ⑤⑥ 설명 문장, 킹세종 템플릿 말풍선
    ├── llm_feedback.py        # ⑥ 킹세종 LLM 말풍선
    └── stroke_guide.py        # 정답 획 → 바른 획순 문장
data/
├── fonts/                     # 정답 폰트 파일
└── extracted/<폰트 id>/       # 폰트에서 뽑은 조합 재료 + 정답 획 사전
docs/                          # 판정 방법, 정답 획 데이터 형식, JSON Schema
scripts/                       # JSON Schema 내보내기, 필기 테스트 서버, 획 데이터 검수, 판정 시간 측정
outputs/                       # 검수 그림 등 생성물
tests/                         # pytest, 예시 요청/응답
```

## 라이선스

코드는 [MIT](LICENSE). 정답 폰트와 폰트에서 뽑은 정답 획 데이터는 레포에 없으며 폰트 제작처의 라이선스를 따릅니다. 재배포 가능한 정답 획 데이터셋은 [kingsejong-hangeul-stroke](https://github.com/kingsejong-hangeul-seodang/kingsejong-hangeul-stroke)(SIL OFL 1.1)에 있습니다.

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import importlib.util
import os

try:
    import google.generativeai as genai
except ImportError:
    genai = None

# =========================================================
# 1. 모델 파이썬 파일 불러오기
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "main.py")

spec = importlib.util.spec_from_file_location("eu_bot_model", MODEL_FILE)
eu_bot_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eu_bot_model)


# =========================================================
# 2. FastAPI 및 Gemini API 설정
# =========================================================
app = FastAPI(title="EU-Bot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
llm_model = None

if genai and GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    llm_model = genai.GenerativeModel("gemini-2.5-flash")


# =========================================================
# 3. 요청/응답 데이터 형식 (기존과 동일)
# =========================================================
class ChatRequest(BaseModel):
    question: str
    dept: str | None = None
    model_type: str | None = None
    word: str | None = None

class ChatResponse(BaseModel):
    answer: str
    category: str
    score: float
    method: str
    sources: list[str]


class AbbreviationItem(BaseModel):
    abbr: str
    full_name: str


@app.get("/")
def root():
    return {"message": "EU-Bot API 서버가 실행 중입니다.", "status": "ok"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "gemini_enabled": llm_model is not None,
    }


@app.get("/abbreviations", response_model=list[AbbreviationItem])
def abbreviations(word: str = ""):
    word = word.strip()
    aliases = sorted(eu_bot_model.ALIAS_MAP.items(), key=lambda item: item[0].lower())

    if word:
        compact_word = eu_bot_model.compact(word)
        aliases = [
            (abbr, full_name)
            for abbr, full_name in aliases
            if compact_word in eu_bot_model.compact(abbr)
            or compact_word in eu_bot_model.compact(full_name)
        ]

    return [
        AbbreviationItem(abbr=abbr, full_name=full_name)
        for abbr, full_name in aliases
    ]


def apply_dept_context(question: str, dept: str | None) -> str:
    if not dept:
        return question

    expanded_question = eu_bot_model.expand_aliases(question)
    schedule_keywords = [
        "언제", "날짜", "일정", "기간", "어디", "장소", "몇월", "며칠",
        "캘린더", "종강", "개강", "시험", "중간고사", "기말고사", "수강신청",
        "입학식", "드림데이즈",
    ]
    curriculum_keywords = [
        "교육과정", "커리큘럼", "과목", "전필", "전선", "전공필수", "전공선택",
        "전공기초", "교필", "교선", "교양필수", "교양선택", "학점", "졸업학점",
        "수업", "이수", "시간표", "학년",
    ]
    dept_keywords = [
        "의아", "의료IT", "의료아이티", "빅융", "빅데이터의료융합",
        "빅인", "빅데이터인공지능", "첨단", "첨단학부",
        "스의정", "스마트의료정보", "22학번", "24학번", "25학번", "26학번",
        "22교육과정", "24교육과정", "26교육과정",
    ]

    if eu_bot_model.contains_any(expanded_question, schedule_keywords):
        return question

    if not eu_bot_model.contains_any(expanded_question, curriculum_keywords):
        return question

    if any(keyword in expanded_question for keyword in dept_keywords):
        return question

    return f"{dept} {question}"


# =========================================================
# 5. 챗봇 답변 API (핵심 연동 부분)
# =========================================================
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    question = req.question.strip()

    if not question:
        return ChatResponse(
            answer="질문을 입력해주세요.", category="", score=0.0, method="empty", sources=[]
        )

    model_question = apply_dept_context(question, req.dept)
    result = eu_bot_model.answer_question(model_question)
    raw_answer = eu_bot_model.strip_keyword_tag(result.get("answer", ""))

    if llm_model is not None:
        try:
            prompt = f"""
        당신은 을지대학교 학생들의 질문에 답변해주는 친절한 학사 지원 스마트 비서 'EU-Bot'입니다.
        아래 [검색된 정보]를 바탕으로 [사용자 질문]에 대한 답변을 자연스럽고 예의 바른 문장으로 작성해주세요.
        
        조건:
        1. [검색된 정보]에 없는 내용은 절대 지어내지 마세요.
        2. 가독성을 위해 적절히 줄바꿈이나 글머리 기호를 사용해주세요.
        3. 학생에게 도움이 될 만한 따뜻한 인사말이나 맺음말을 가볍게 덧붙여주세요.

        [사용자 질문]: {question}
        [검색된 정보]: {raw_answer}
        """
            response = llm_model.generate_content(prompt)
            final_answer = response.text
            method_used = result.get("method", "") + " + Gemini_API"
        except Exception:
            final_answer = raw_answer
            method_used = result.get("method", "")
    else:
        final_answer = raw_answer
        method_used = result.get("method", "")

    # 🌟 5. 최종 결과 반환
    return ChatResponse(
        answer=final_answer,
        category=result.get("category", ""),
        score=float(result.get("score", 0.0)),
        method=method_used,
        sources=[
            os.path.basename(eu_bot_model.JSON_PATH),
            "EU-Bot_통합_학습데이터.csv"
        ]
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api_server:app", host="0.0.0.0", port=port, reload=False)

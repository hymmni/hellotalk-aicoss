from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import pipeline
import torch
import logging
import re

app = FastAPI()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 모델 로딩
try:
    pipe = pipeline(
        "text-generation",
        model="MLP-KTLim/llama-3-Korean-Bllossom-8B",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    pipe.model.eval()
    logger.info("[o] LLM 모델 로딩 완료")
except Exception as e:
    logger.error(f"[x] 모델 로딩 실패: {e}")
    raise RuntimeError("모델 로딩 실패")

# 헬스 체크
@app.get("/health")
def health():
    try:
        _ = pipe(
            "사용자: 테스트\n키오스크:",
            max_new_tokens=1,
            do_sample=False,         # 샘플링 제거 (안정적)
            temperature=0.7,
            top_p=0.9
        )
        return JSONResponse({"status": "ok"})
    except Exception as e:
        return JSONResponse({"status": "error", "detail": str(e)}, status_code=503)

# 입력 정제 함수
def clean_transcription(text: str) -> str:
    text = re.sub(r"^[^\w가-힣]+", "", text)
    text = re.sub(r"\b[a-zA-Z]\b", "", text)
    text = re.sub(r"[^\w\s가-힣.,?!]", "", text)
    return text.strip()

# 프롬프트 설정
PROMPT = """
"수납할래요"라는 입력이 들어오면 "화면에 개인정보를 입력해주세요"라고 대답
"입력했어요"라는 입력이 들어오면 "오늘 피부과 진료 내역이 확인되었습니다. 본인 부담금은 5300원입니다. 결제하시겠습니까?"라고 대답
"결제할게요"라는 입력이 들어오면 "결제는 카드로 진행됩니다. 화면 오른쪽 단말기에 카드를 꽂아주세요. 현금 결제를 원하시는 경우 안내 데스크에서 진행해주세요"라고 대답
"약은 어디서 받아요?"라는 입력이 들어오면 "약은 본관 1층 원외약국에서 받으실 수 있습니다. 엘리베이터 앞을 지나 오른쪽으로 가시면 됩니다."라고 대답

"""

# LLM 생성
@app.post("/llm")
async def generate(request: Request):
    data = await request.json()
    user_input = clean_transcription(data.get("text", ""))

    # Chat 형식 프롬프트 구성
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": user_input}
    ]

    prompt = pipe.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # 종료 토큰 설정
    terminators = [
        pipe.tokenizer.eos_token_id,
        pipe.tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]

    output = pipe(
        prompt,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.6,
        top_p=0.9,
        eos_token_id=terminators
    )

    if not output or "generated_text" not in output[0]:
        logger.error("[x] LLM 응답 생성 실패")
        return JSONResponse({"text": "응답 생성 실패"}, status_code=500)

    generated = output[0]["generated_text"]
    response = generated[len(prompt):].strip()  # 프롬프트 제외한 부분만 추출

    logger.info(f"[LLM] 입력: {user_input}")
    logger.info(f"[LLM] 응답: {response}")

    return JSONResponse({"text": response})
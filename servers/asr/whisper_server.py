from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from io import BytesIO
from pydub import AudioSegment
import logging

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI()

# 모델 로딩
MODEL_DIR = "/data/bootcamp/bootcamp/work_ID0/whisper_senior/whisper_finetune/outputs/whisper-finetuned-ko_senior"
processor = WhisperProcessor.from_pretrained(MODEL_DIR)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_DIR).to("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Whisper 모델 로딩 완료")

@app.get("/health")
def health():
    try:
        dummy = torch.zeros(1, 80, 3000).to(model.device)
        _ = model.generate(dummy, max_new_tokens=1)
        return JSONResponse({"status": "ok"})
    except Exception as e:
        logger.error("[x] STT health check failed", exc_info=e)
        return JSONResponse({"status": "error", "detail": str(e)}, status_code=503)

@app.post("/stt")
async def transcribe(file: UploadFile = File(...)):
    logger.info(f"업로드된 파일: {file.filename}")

    try:
        # 업로드된 blob 데이터 읽기
        audio_bytes = await file.read()

        # pydub을 통해 webm → wav 변환
        audio = AudioSegment.from_file(BytesIO(audio_bytes), format="webm")
        wav_io = BytesIO()
        audio.export(wav_io, format="wav")
        wav_io.seek(0)

        # torchaudio로 wav 로딩
        waveform, sampling_rate = torchaudio.load(wav_io)

        if waveform.shape[0] > 1:
            logger.info("멀티채널 입력 감지 → 모노 변환")
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        if sampling_rate != 16000:
            logger.info(f"샘플레이트 변환: {sampling_rate}Hz → 16000Hz")
            resampler = torchaudio.transforms.Resample(orig_freq=sampling_rate, new_freq=16000)
            waveform = resampler(waveform)

        input_features = processor(
            waveform.squeeze(),
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features.to(model.device)

        predicted_ids = model.generate(input_features)
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

        logger.info(f"인식 결과: {transcription}")
        return JSONResponse({"text": transcription})

    except Exception as e:
        logger.error("STT 처리 중 오류 발생", exc_info=e)
        return JSONResponse({"text": "", "error": str(e)}, status_code=500)

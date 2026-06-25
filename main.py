import asyncio
import io
import os
import re
import shutil
import tempfile
from pathlib import Path

# =========================================================================
# 關鍵修正：停用 Windows CPU 的 OneDNN 加速，避開底層 pir::ArrayAttribute 不支援的 Bug
# =========================================================================
os.environ["FLAGS_use_onednn"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"       # 停用有 bug 的 PIR 執行引擎
os.environ["FLAGS_enable_new_executor"] = "0"  # 回退到舊版 executor
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import fitz  # PyMuPDF
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image

app = FastAPI(title="PDF OCR Test API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化全域 OCR 引擎（移除廢棄的 use_gpu，改用 PaddleX 標準的 device="cpu"）
ocr = PaddleOCR(use_angle_cls=False, lang="ch", use_gpu=False)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


def extract_exam_id_from_page(page) -> str:
    """辨識單頁 PDF 內的准考證號碼"""
    text = page.get_text()
    print(f"[DEBUG] page.get_text() =\n{repr(text[:500])}")
    match = re.search(r"准考證號碼[:：\s]*([A-Za-z0-9][A-Za-z0-9\-]+)", text)
    if match:
        print(f"[DEBUG] text match found: {match.group(1)}")
        return match.group(1)

    pix = page.get_pixmap(dpi=200)
    img_data = pix.tobytes("png")
    image = Image.open(io.BytesIO(img_data)).convert("RGB")
    img_np = np.array(image)

    result = ocr.ocr(img_np)
    if result and result[0]:
        for line in result[0]:
            line_text = line[1][0]
            print(f"[DEBUG] OCR line: {repr(line_text)}")
            match = re.search(r"准考證號(碼)?[:：\s]*([A-Za-z0-9][A-Za-z0-9\-]+)", line_text)
            if match:
                print(f"[DEBUG] OCR match found: {match.group(2)}")
                return match.group(2)
    return None


def process_pdf_splitting(file_path: str):
    """核心切分與歸檔邏輯"""
    doc = fitz.open(file_path)
    report_summary = []

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            exam_id = extract_exam_id_from_page(page)

            if not exam_id:
                exam_id = f"unknown_page_{page_num + 1}"

            target_dir = DATA_DIR / exam_id
            target_dir.mkdir(parents=True, exist_ok=True)
            output_file_path = target_dir / f"{exam_id}.pdf"

            new_doc = fitz.open()
            new_doc.insert_pdf(doc, from_page=page_num, to_page=page_num)

            if output_file_path.exists():
                existing_doc = fitz.open(str(output_file_path))
                combined_doc = fitz.open()
                combined_doc.insert_pdf(existing_doc)
                combined_doc.insert_pdf(new_doc)

                existing_doc.close()
                new_doc.close()

                # Bug 2 fix: 先存 temp 再原子替換，避免 Windows 上覆寫剛關閉的檔案失敗
                tmp_fd, tmp_path = tempfile.mkstemp(suffix=".pdf", dir=str(target_dir))
                os.close(tmp_fd)
                combined_doc.save(tmp_path, garbage=4, deflate=True)
                combined_doc.close()
                os.replace(tmp_path, str(output_file_path))
            else:
                new_doc.save(str(output_file_path))
                new_doc.close()

            report_summary.append({"page": page_num + 1, "exam_id": exam_id})

        return report_summary

    finally:
        doc.close()
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass


@app.get("/")
async def read_index():
    return FileResponse(str(BASE_DIR / "index.html"))


@app.post("/api/v1/pdf/upload-and-split")
async def upload_and_split_pdf(file: UploadFile = File(...)):
    # Bug 5 fix: filename 可能為 None
    if not file.filename or not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支援上傳 PDF 檔案")

    # Bug 3 fix: 用 await file.read() 取代同步 shutil.copyfileobj
    temp_file_path = BASE_DIR / f"temp_{file.filename}"
    content = await file.read()
    with open(temp_file_path, "wb") as buffer:
        buffer.write(content)

    try:
        # Bug 1 fix: 用 run_in_executor 避免 blocking OCR 卡死 event loop
        loop = asyncio.get_event_loop()
        result_summary = await loop.run_in_executor(
            None, process_pdf_splitting, str(temp_file_path)
        )
        return {
            "status": "success",
            "message": "PDF 處理與切分完成",
            "data_directory": str(DATA_DIR),
            "summary": result_summary,
        }
    except Exception as e:
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"系統處理失敗: {str(e)}")
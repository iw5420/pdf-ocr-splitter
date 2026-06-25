import asyncio
import io
import os
import re
import tempfile
from pathlib import Path

# 停用 Windows CPU 的 OneDNN 加速，避開 pir::ArrayAttribute 不支援的 Bug
os.environ["FLAGS_use_onednn"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_new_executor"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import fitz  # PyMuPDF
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image

app = FastAPI(title="PDF OCR Splitter API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ocr = PaddleOCR(use_angle_cls=False, lang="ch", use_gpu=False)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# 各欄位的 regex
_PATTERNS = {
    "year":    re.compile(r"年\s*度[:：\s]*(\d{4})"),
    "lang":    re.compile(r"語\s*言[:：\s]*([A-Za-z][A-Za-z0-9]*)"),
    "volume":  re.compile(r"卷\s*別[:：\s]*([A-Za-z0-9]+)"),
    "exam_id": re.compile(r"准考證號碼?[:：\s]*([A-Za-z0-9][A-Za-z0-9\-]+)"),
    "sheet":   re.compile(r"答案卷[:：\s]*(\d+)"),
}


def _search_all(text: str) -> dict:
    """對一段文字套用所有 pattern，回傳已找到的欄位。"""
    result = {}
    for key, pattern in _PATTERNS.items():
        m = pattern.search(text)
        if m:
            result[key] = m.group(1)
    return result


def extract_fields_from_page(page) -> dict:
    """
    從單頁 PDF 抽取：年度、語言、卷別、准考證號碼、答案卷。
    優先讀文字層，不足再用 OCR 補齊。
    回傳 dict，缺少的欄位不包含在內。
    """
    fields = _search_all(page.get_text())

    # 文字層已全部找到就直接回傳
    if len(fields) == len(_PATTERNS):
        return fields

    # 渲染成圖片做 OCR
    pix = page.get_pixmap(dpi=200)
    img_np = np.array(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))
    result = ocr.ocr(img_np)

    if result and result[0]:
        for line in result[0]:
            line_text = line[1][0]
            for key, pattern in _PATTERNS.items():
                if key not in fields:
                    m = pattern.search(line_text)
                    if m:
                        fields[key] = m.group(1)

    return fields


def build_output_path(fields: dict, page_num: int) -> Path:
    """
    依欄位組出輸出路徑：data/{年度}/{語言}/{卷別}/{准考證號碼}/{答案卷}.pdf
    缺少的欄位以 unknown 填補。
    """
    year    = fields.get("year",    f"unknown_year")
    lang    = fields.get("lang",    f"unknown_lang")
    volume  = fields.get("volume",  f"unknown_volume")
    exam_id = fields.get("exam_id", f"unknown_id_p{page_num}")
    sheet   = fields.get("sheet",   f"unknown_sheet_p{page_num}")

    filename = f"{sheet.zfill(2)}.pdf"   # 確保兩位數，如 01.pdf
    return DATA_DIR / year / lang / volume / exam_id / filename


def process_pdf_splitting(file_path: str):
    """核心切分與歸檔邏輯"""
    doc = fitz.open(file_path)
    report_summary = []

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            fields = extract_fields_from_page(page)
            output_file_path = build_output_path(fields, page_num + 1)
            output_file_path.parent.mkdir(parents=True, exist_ok=True)

            new_doc = fitz.open()
            new_doc.insert_pdf(doc, from_page=page_num, to_page=page_num)

            if output_file_path.exists():
                existing_doc = fitz.open(str(output_file_path))
                combined_doc = fitz.open()
                combined_doc.insert_pdf(existing_doc)
                combined_doc.insert_pdf(new_doc)
                existing_doc.close()
                new_doc.close()

                tmp_fd, tmp_path = tempfile.mkstemp(
                    suffix=".pdf", dir=str(output_file_path.parent)
                )
                os.close(tmp_fd)
                combined_doc.save(tmp_path, garbage=4, deflate=True)
                combined_doc.close()
                os.replace(tmp_path, str(output_file_path))
            else:
                new_doc.save(str(output_file_path))
                new_doc.close()

            report_summary.append({
                "page":    page_num + 1,
                "fields":  fields,
                "output":  str(output_file_path.relative_to(BASE_DIR)),
            })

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
    if not file.filename or not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支援上傳 PDF 檔案")

    temp_file_path = BASE_DIR / f"temp_{file.filename}"
    content = await file.read()
    with open(temp_file_path, "wb") as buffer:
        buffer.write(content)

    try:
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

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

import numpy as np
import cv2
import os
import uuid
from pathlib import Path

from .core.preprocess import preprocess_image
from .core.priors import extract_boxes
from .core.masking import build_mask_from_boxes, overlay_mask
from .core.inpaint import inpaint_image
from .core.metrics import compute_metrics

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = BASE_DIR / "runtime"
RUNTIME_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


def sess_dir(session_id: str) -> Path:
    d = RUNTIME_DIR / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="空文件。")

    # 生成 session
    sid = uuid.uuid4().hex[:12]
    d = sess_dir(sid)

    # 预处理成 224×224 RGB
    img = preprocess_image(content, target=224)  # np.uint8 RGB(224,224,3)

    # 存原图
    cv2.imwrite(str(d / "original.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    # 第三章：语义候选框（可替换为你的 SPE/VLM 输出）
    boxes = extract_boxes(img)  # list[dict]

    return {"session_id": sid, "boxes": boxes}


@app.get("/api/image/{session_id}/{kind}")
def api_get_image(session_id: str, kind: str):
    d = sess_dir(session_id)
    mapping = {
        "original": d / "original.png",
        "mask_vis": d / "mask_vis.png",
        "result": d / "result.png",
    }
    p = mapping.get(kind)
    if p is None or (not p.exists()):
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(p)


@app.post("/api/mask")
async def api_mask(
    session_id: str = Form(...),
    selected_box_ids: str = Form(""),  # JSON list: ["0","1"]
    expand_px: int = Form(6),
):
    d = sess_dir(session_id)
    orig_path = d / "original.png"
    if not orig_path.exists():
        raise HTTPException(status_code=404, detail="session not found")

    img_bgr = cv2.imread(str(orig_path))
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 解析 box ids
    import json
    try:
        ids = json.loads(selected_box_ids) if selected_box_ids else []
        ids = [str(x) for x in ids]
    except Exception:
        raise HTTPException(status_code=400, detail="selected_box_ids 必须是 JSON list")

    # 这里为了简单：前端会把当前 boxes 也传过来更严谨
    # 但我们保持接口简洁：mask 由 selected ids 对应默认候选框构造
    boxes = extract_boxes(img)

    mask = build_mask_from_boxes(img.shape[:2], boxes, ids, expand_px=int(expand_px))
    np.save(str(d / "mask.npy"), mask.astype(np.uint8))

    # 生成 mask 可视化
    mask_vis = overlay_mask(img, mask)
    cv2.imwrite(str(d / "mask_vis.png"), cv2.cvtColor(mask_vis, cv2.COLOR_RGB2BGR))

    return {"ok": True, "mask_area": int(mask.sum())}


@app.post("/api/inpaint")
async def api_inpaint(
    session_id: str = Form(...),
    engine: str = Form("opencv_telea"),  # opencv_telea / placeholder / api
    api_url: str = Form(""),
    radius: int = Form(3),
):
    d = sess_dir(session_id)
    orig_path = d / "original.png"
    mask_path = d / "mask.npy"

    if not orig_path.exists():
        raise HTTPException(status_code=404, detail="session not found")
    if not mask_path.exists():
        raise HTTPException(status_code=400, detail="请先生成掩码")

    img_bgr = cv2.imread(str(orig_path))
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mask = np.load(str(mask_path)).astype(np.uint8)  # 0/1

    # 第四章：补全引擎（默认 OpenCV，可替换你的 Inpaint-MAE 或 API）
    result = inpaint_image(img, mask, engine=engine, api_url=api_url, radius=int(radius))

    cv2.imwrite(str(d / "result.png"), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

    metrics = compute_metrics(img, result, mask)
    return {"ok": True, "metrics": metrics}


@app.get("/api/download/{session_id}")
def api_download(session_id: str):
    d = sess_dir(session_id)
    p = d / "result.png"
    if not p.exists():
        raise HTTPException(status_code=404, detail="result not found")
    return FileResponse(p, filename=f"inpaint_{session_id}.png", media_type="image/png")
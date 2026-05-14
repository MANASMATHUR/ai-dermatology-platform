from __future__ import annotations

import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException

from backend.app.ai.inference.skin_scan_pipeline import SkinScanPipeline

router = APIRouter(prefix="/api/v1/analyze", tags=["Skin Analysis"])

pipeline = SkinScanPipeline()


@router.post("/skin")
async def analyze_skin(
    image: UploadFile | None = File(default=None),
    file: UploadFile | None = File(default=None),
):
    """
    Analyze skin image.

    Accepts multipart image upload with either field name:
    - image
    - file

    Example:
        curl -X POST "http://127.0.0.1:8000/api/v1/analyze/skin" \
          -F "image=@test_face.jpeg"

        curl -X POST "http://127.0.0.1:8000/api/v1/analyze/skin" \
          -F "file=@test_face.jpeg"
    """
    upload = image or file

    if upload is None:
        raise HTTPException(
            status_code=400,
            detail="Missing image file. Use multipart field 'image' or 'file'.",
        )

    if not upload.content_type or not upload.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Only image files are allowed",
        )

    image_bytes = await upload.read()

    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=400,
            detail="Empty image file",
        )

    np_buffer = np.frombuffer(image_bytes, np.uint8)
    decoded_image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)

    if decoded_image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file",
        )

    try:
        return pipeline.analyze(
            image=decoded_image,
            scan_id=upload.filename,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Skin analysis failed: {exc}",
        ) from exc

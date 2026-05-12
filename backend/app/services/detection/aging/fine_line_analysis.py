from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np

from fine_line_analysis import FineLineAnalyzer, FineLineAnalyzerConfig

app = FastAPI()

fine_line_analyzer = FineLineAnalyzer(
    FineLineAnalyzerConfig(
        enable_debug=False,
    )
)

@app.post("/analyze/fine-lines")
async def analyze_fine_lines(file: UploadFile = File(...)):
    image_bytes = await file.read()
    np_buffer = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)

    result = fine_line_analyzer.analyze(
        image=image,
        request_id=file.filename,
    )

    return result

# AGENTS.md

You are working on GlowUp / AI Dermatology Platform.

Main rules:
- Do not analyze or modify JPG, PNG, JPEG, WEBP, MP4, videos, model weights, cache files, node_modules, .venv, __pycache__, .git, dist, build, .next, or binary assets.
- Only inspect source code, configs, scripts, tests, docs, requirements, Docker files, CI files, and dataset metadata/config files.
- Do not create fake AI predictions.
- If model weights are missing, return controlled `model_not_available` status.
- Keep all outputs JSON-safe.
- Do not leak local absolute paths in API responses.
- Use safe language: “AI-estimated visual indicators”, “not a medical diagnosis”, “consult a dermatologist for medical concerns”.
- Do not claim diagnosis or guaranteed results.
- Prefer improving existing files over creating duplicates.
- Keep code typed, logged, modular, secure, and testable.
- Do not rewrite unrelated files.

Final model stack:
- Face detection: MediaPipe Face Detection
- Face landmarks: MediaPipe Face Mesh
- Face parsing: BiSeNet face parsing
- Skin segmentation: U-Net skin segmentation
- Facial region masks: MediaPipe Face Mesh + polygon masks
- Acne detection: YOLOv8n detection
- Acne refinement: U-Net mask refinement
- Pigmentation: U-Net segmentation + LAB color analysis
- Melasma-like analysis: rule-based symmetry + LAB patch analysis
- PIH-like marks: YOLOv8n spot detector + LAB/HSV analysis
- UV-damage-like indicators: LAB/HSV texture + pigmentation pattern analysis
- Wrinkles/fine lines: OpenCV line/texture analysis + region masks
- Pores: OpenCV texture analysis + region masks
- Oiliness: HSV/LAB specular highlight analysis
- Dryness: OpenCV texture roughness analysis
- Redness: HSV/LAB redness analysis
- Skin tone/Fitzpatrick: LAB + YCbCr calibrated classifier
- Skin type: LightGBM fusion model
- Product match: ingredient rules + LightGBM compatibility scorer
- Routine recommendation: rule engine + LightGBM ranking model
- Report generation: structured rule-based JSON generator

Always run or recommend:
- python -m compileall backend training
- pytest -q
- ruff check backend tests

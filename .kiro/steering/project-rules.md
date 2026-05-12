---
title: "AI Dermatology Project Rules"
inclusion: always
---

# Project Rules

This is an existing AI dermatology platform repository.

DO NOT overwrite existing progress.

DO NOT delete, rename, or replace existing files unless explicitly required.

Before editing any file:
1. Inspect existing code.
2. Preserve existing public APIs/classes/functions.
3. Improve incrementally.
4. Add missing production-grade logic.
5. Keep imports clean.
6. Maintain FastAPI compatibility.

Current project goal:
Build a production-grade AI skincare/dermatology backend that detects:
- face region
- face mesh
- skin regions
- acne
- pigmentation
- redness
- wrinkles
- texture
- oiliness/dryness
- skin tone
- longitudinal progress
- ingredient conflicts
- skincare recommendations

Important language rule:
Never use medical diagnosis language.
Use:
- "AI-estimated visual indicators"
- "skin concern likelihood"
- "visual analysis result"
- "not a clinical diagnosis"

Core stack:
- FastAPI
- OpenCV
- NumPy
- PyTorch
- MediaPipe
- YOLOv8/YOLOv11
- Redis
- MongoDB
- Supabase
- Docker
- GitHub Actions

Data/model references for future integration:
- Google Health Derm Foundation
- MONET Dermatology Foundation Model
- DermaDetectAI-style reference architecture

Implementation priority:
1. Complete existing service files.
2. Add missing pipeline orchestrators.
3. Add tests.
4. Add API routes.
5. Add safe config/env handling.
6. Do not build marketing website pages.

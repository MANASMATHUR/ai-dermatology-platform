# Design — AI Dermatology Backend

## Architecture

The backend is a modular FastAPI AI service.

Main pipeline:

Upload Image
→ Image Validation
→ Face Detection
→ Face Mesh
→ Skin Segmentation
→ Acne Analysis
→ Pigmentation Analysis
→ Redness Analysis
→ Texture Analysis
→ Aging Analysis
→ Skin Tone Calibration
→ Recommendation Engine
→ Unified JSON Report

## Service Folders

Existing folders must be reused:

- backend/app/services/face_acquisition
- backend/app/services/segmentation
- backend/app/services/detection/acne
- backend/app/services/detection/pigmentation
- backend/app/services/detection/redness
- backend/app/services/detection/texture
- backend/app/services/detection/aging
- backend/app/services/ethnicity
- backend/app/services/recommendation
- backend/app/services/temporal
- backend/app/services/inference

## Database Usage

MongoDB:
- scan metadata
- analysis reports
- longitudinal history

Supabase:
- auth
- storage
- user profiles

Redis:
- caching
- async task queues
- inference job status

## Safety

All reports must say:
"This is an AI-estimated visual analysis and not a medical diagnosis."

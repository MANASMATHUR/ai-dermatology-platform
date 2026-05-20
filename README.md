# GlowUp AI Dermatology Platform 🧬✨

[![Turborepo](https://img.shields.io/badge/built%20with-Turborepo-red)](https://turbo.build/)
[![Next.js](https://img.shields.io/badge/frontend-Next.js%2014-black)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**GlowUp** is a clinical-grade AI dermatology ecosystem designed to democratize access to advanced skin health intelligence. By combining computer vision, deep learning, and dermatological expertise, GlowUp provides users with real-time analysis, personalized skincare routines, and long-term health tracking.

---

## 📑 Table of Contents
- [✨ Core Vision](#-core-vision)
- [🏗️ System Architecture](#️-system-architecture)
- [🧠 The AI Vision Pipeline](#-the-ai-vision-pipeline)
- [🚀 Detailed Feature Set](#-detailed-feature-set)
- [📂 Monorepo Structure](#-monorepo-structure)
- [🛠️ Tech Stack](#️-tech-stack)
- [🏁 Getting Started](#-getting-started)
- [🔒 Privacy & Compliance](#-privacy--compliance)

---

## ✨ Core Vision
Most skincare is trial and error. GlowUp eliminates the guesswork by providing **objective visual data**. Our platform doesn't just "guess" skin types; it measures metrics like sebum levels, lesion density, and wrinkle depth using state-of-the-art vision models, mapping them to a unified **Skin Health Score (0-100)**.

---

## 🏗️ System Architecture

GlowUp utilizes a high-performance monorepo architecture to sync data across Web, Mobile, and specialized AI workers.

```mermaid
graph TD
    subgraph Clients
        Web[Next.js App]
        Mobile[React Native/Expo]
        Flutter[Flutter App]
    end

    subgraph API_Layer
        Gate[Nginx / API Gateway]
        Fast[FastAPI Service]
    end

    subgraph AI_Engine
        Stage1[Face Detection & Quality Gate]
        Stage2[SAM2 Skin Segmentation]
        Stage3[Indicator Extraction - Acne/Aging/Pigment]
        Stage4[LLM Recommendation Engine]
    end

    subgraph Data_Persistence
        PG[(PostgreSQL - Auth/Users)]
        MG[(MongoDB - Reports/History)]
        RD[(Redis - Rate Limiting/Cache)]
        S3[Cloudinary/S3 - Assets]
    end

    Web & Mobile & Flutter --> Gate
    Gate --> Fast
    Fast --> Stage1
    Stage1 --> Stage2 --> Stage3 --> Stage4
    Fast --> PG & MG & RD
    Fast --> S3
```

---

## 🧠 The AI Vision Pipeline

When a user uploads a scan, the backend initiates a complex orchestration pipeline:

1.  **Face Acquisition & Quality Gate**:
    - Uses **MediaPipe** for 468-point landmark detection.
    - Evaluates lighting, blur, and pose. If quality is low, the user is guided to re-capture.
2.  **Skin Segmentation**:
    - Utilizes **SAM2 (Segment Anything Model 2)** to isolate skin from hair, background, and accessories.
3.  **Pathology Extraction**:
    - **Acne**: YOLO-based detection of inflammatory vs. non-inflammatory lesions.
    - **Pigmentation**: Colorimetry analysis to detect hyperpigmentation and redness.
    - **Aging**: Gabor filters and CNNs to measure wrinkle depth and texture uniformity.
4.  **Routine Generation**:
    - A specialized **RAG (Retrieval-Augmented Generation)** pipeline checks the extracted metrics against a dictionary of 10,000+ ingredients to recommend safe products.

---

## 🚀 Detailed Feature Set

### 🔍 AI Skin Scan
- **Live Face Capture**: Guided interface with real-time "Face in Frame" detection.
- **Indicator Overlays**: View results directly on your face with interactive heatmaps.
- **Deep-Dive Reports**: Granular analysis for Acne, Pigmentation, and Aging.

### 📅 Smart Routines & Planner
- **Dynamic AM/PM Logic**: Routines that adjust based on your current skin health and weather (UV Index, Humidity).
- **Ingredient Conflict Detection**: Alerts if you attempt to use conflicting actives (e.g., Vitamin C + Retinol).
- **Adherence Tracking**: Visual progress logs of routine consistency.

### 📈 Progress & Analytics
- **30-Day Trend Lines**: Watch your Skin Score improve as your routine takes effect.
- **Before & After Comparison**: Side-by-side visual history of your skin's journey.
- **Glow Score**: A special metric measuring skin radiance and hydration.

---

## 📂 Monorepo Structure

```text
├── apps
│   ├── web/               # Next.js 14 Dashboard & Landing Page
│   ├── mobile/            # React Native App (Expo)
│   └── flutter_app/       # Alternative Flutter Implementation
├── backend
│   ├── app/
│   │   ├── api/           # FastAPI Routers (v1 Endpoints)
│   │   ├── services/      # AI Orchestration & Logic
│   │   └── core/          # Security & Config
│   └── ai/                # Pure ML modules and Model weights
├── packages
│   ├── shared-types/      # Centralized TS interfaces for Web/Mobile
│   ├── ui/                # Shared Tailwind/React Components
│   └── config/            # Shared ESLint/Tailwind/TS Configs
├── infra/                 # Docker, K8s, and Terraform configurations
└── README.md              # You are here
```

---

## 🛠️ Tech Stack

### Frontend & Mobile
- **Next.js 14 (App Router)**: Core web platform.
- **Framer Motion**: Premium, smooth micro-animations.
- **Recharts**: High-performance data visualization for health metrics.
- **Zustand**: Lightweight global state management.
- **Lucide Icons**: Consistent, clean iconography.

### Backend & AI
- **FastAPI**: Asynchronous Python API.
- **PyTorch**: Deep learning framework for inference.
- **OpenCV**: Image preprocessing and computer vision tasks.
- **ONNX Runtime**: High-speed model inference for production.
- **PostgreSQL & MongoDB**: Hybrid data strategy for structured vs. document data.

---

## 🏁 Getting Started

### 1. Repository Setup
```bash
# Install pnpm if you haven't
npm install -g pnpm

# Clone and install dependencies
git clone https://github.com/your-repo/glowup.git
cd glowup
pnpm install
```

### 2. Backend Initialization
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Run the FastAPI server
uvicorn backend.app.main:app --reload
```

### 3. Frontend Execution
```bash
# From the root directory
pnpm dev
```

---

## 🔒 Privacy & Compliance
- **Data Encryption**: All PII (Personally Identifiable Information) and scan images are encrypted using AES-256.
- **Medical Disclaimer**: GlowUp is an educational tool. All outputs are AI-estimated indicators and do not constitute a medical diagnosis.
- **Privacy First**: We utilize local-first processing where possible to minimize data transmission.

---

Developed with ❤️ by the **GlowUp Tech Co** Team.

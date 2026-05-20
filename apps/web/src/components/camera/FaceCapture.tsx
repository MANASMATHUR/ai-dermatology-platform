'use client'

import { useRef, useState, useCallback } from 'react'
import Webcam from 'react-webcam'
import { Camera, RefreshCcw, Check, X, ShieldAlert } from 'lucide-react'

interface Props {
  onCapture: (imageBlob: Blob) => void
  onCancel: () => void
}

export function FaceCapture({ onCapture, onCancel }: Props) {
  const webcamRef = useRef<Webcam>(null)
  const [capturedImage, setCapturedImage] = useState<string | null>(null)

  const capture = useCallback(() => {
    const imageSrc = webcamRef.current?.getScreenshot()
    if (imageSrc) {
      setCapturedImage(imageSrc)
    }
  }, [webcamRef])

  const confirmCapture = async () => {
    if (capturedImage) {
      const response = await fetch(capturedImage)
      const blob = await response.blob()
      onCapture(blob)
    }
  }

  return (
    <div className="relative rounded-2xl overflow-hidden bg-surface shadow-glow-lg border border-surface-border">
      {!capturedImage ? (
        <>
          <Webcam
            audio={false}
            ref={webcamRef}
            screenshotFormat="image/jpeg"
            className="w-full aspect-video md:aspect-square object-cover"
            videoConstraints={{
              facingMode: "user",
              width: 1280,
              height: 720
            }}
          />
          {/* Scan Overlay */}
          <div className="absolute inset-0 pointer-events-none border-[40px] border-black/40">
            <div className="w-full h-full border-2 border-brand-400/50 rounded-[10%] scan-overlay" />
          </div>

          <div className="absolute bottom-6 inset-x-0 flex flex-col items-center gap-4">
             <div className="flex items-center gap-2 px-4 py-2 rounded-full glass-light text-xs font-500 text-white">
                <ShieldAlert size={14} className="text-glow-400" />
                Keep your face centered and well lit
             </div>
             <div className="flex items-center gap-6">
                <button onClick={onCancel} className="p-4 rounded-full glass hover:bg-white/10 text-white">
                  <X size={24} />
                </button>
                <button
                  onClick={capture}
                  className="p-6 rounded-full bg-brand-500 text-white shadow-glow-md hover:scale-105 transition-transform"
                >
                  <Camera size={32} />
                </button>
                <div className="w-12 h-12" /> {/* Spacer */}
             </div>
          </div>
        </>
      ) : (
        <div className="relative">
          <img src={capturedImage} alt="Captured" className="w-full aspect-video md:aspect-square object-cover" />
          <div className="absolute bottom-6 inset-x-0 flex items-center justify-center gap-6">
            <button
              onClick={() => setCapturedImage(null)}
              className="flex items-center gap-2 px-6 py-3 rounded-full glass text-white hover:bg-white/10"
            >
              <RefreshCcw size={18} />
              Retake
            </button>
            <button
              onClick={confirmCapture}
              className="flex items-center gap-2 px-8 py-3 rounded-full bg-brand-500 text-white font-600 shadow-glow-md"
            >
              <Check size={18} />
              Analyze
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

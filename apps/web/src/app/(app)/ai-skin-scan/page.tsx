'use client'

import { useState } from 'react'
import { useRouter } from 'next/navigation'
import {
  ArrowLeft, ShieldCheck, Sparkles,
  Search, Loader2, AlertCircle, ChevronRight
} from 'lucide-react'
import { UploadDropzone } from '@/components/camera/UploadDropzone'
import { FaceCapture } from '@/components/camera/FaceCapture'
import { skinAnalysisApi } from '@/lib/api/skinAnalysis'
import { ApiError } from '@/lib/api/client'
import { cacheScanFromUpload } from '@/lib/scanCache'
import type { ScanType } from '@/types/skin'

const scanTypes: { id: ScanType; label: string; desc: string; icon: string }[] = [
  { id: 'full_face', label: 'Full Face', desc: 'Acne, aging and pigmentation', icon: '👤' },
  { id: 'forehead', label: 'Forehead', desc: 'Wrinkles and congestion', icon: '💆' },
  { id: 'cheeks', label: 'Cheeks', desc: 'Pores and redness', icon: '😊' },
  { id: 'chin', label: 'Chin & Jaw', desc: 'Hormonal acne detection', icon: '📐' },
]

function formatApiError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 422) {
      return err.message || 'Image quality was too low. Try brighter, even lighting and a clear face photo.'
    }
    return err.message
  }
  if (err instanceof Error) return err.message
  return 'Failed to analyze image. Please try again.'
}

export default function ScanPage() {
  const router = useRouter()
  const [step, setStep] = useState<'type' | 'capture'>('type')
  const [selectedType, setSelectedType] = useState<ScanType>('full_face')
  const [isCameraOpen, setIsCameraOpen] = useState(false)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleFileSelect = async (file: File) => {
    try {
      setIsAnalyzing(true)
      setError(null)
      const res = await skinAnalysisApi.uploadImage(file, { scan_type: selectedType })
      if (!res.success || !res.request_id) {
        throw new Error(res.message || 'Analysis did not complete successfully.')
      }
      cacheScanFromUpload(res, selectedType)
      router.push(`/ai-skin-scan/report/${res.request_id}`)
    } catch (err: unknown) {
      setError(formatApiError(err))
      setIsAnalyzing(false)
    }
  }

  if (isAnalyzing) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] text-center animate-fade-in">
         <div className="relative mb-8">
            <div className="w-24 h-24 rounded-full border-4 border-brand-500/20 animate-pulse" />
            <Loader2 className="absolute inset-0 m-auto text-brand-400 animate-spin" size={40} />
         </div>
         <h2 className="text-2xl font-bold text-white mb-2">Analyzing your skin...</h2>
         <p style={{ color: '#a78bca' }} className="max-w-xs mx-auto">
            AI-estimated visual indicators only — not a medical diagnosis.
         </p>
         <div className="mt-12 space-y-4 w-full max-w-sm">
            {[
              'Identifying landmarks...',
              'Analyzing texture patterns...',
              'Detecting lesion clusters...',
              'Generating recommendations...',
            ].map((t, i) => (
              <div key={t} className="flex items-center gap-3 px-4 py-3 rounded-xl bg-surface-elevated/40 border border-surface-border">
                 <div className="w-2 h-2 rounded-full bg-brand-400 animate-pulse" style={{ animationDelay: `${i * 0.2}s` }} />
                 <span className="text-sm text-white/80">{t}</span>
              </div>
            ))}
         </div>
      </div>
    )
  }

  return (
    <div className="max-w-4xl mx-auto space-y-8 animate-fade-in">
      <div className="flex items-center justify-between">
        <button
          onClick={() => step === 'capture' ? setStep('type') : router.back()}
          className="btn-ghost"
        >
          <ArrowLeft size={18} />
          Back
        </button>
        <div className="flex items-center gap-2 text-xs font-600" style={{ color: '#6b5a8a' }}>
           <ShieldCheck size={14} className="text-green-500" />
           Privacy Secure · Images Encrypted
        </div>
      </div>

      {step === 'type' ? (
        <div className="space-y-8">
          <div className="text-center">
             <h1 className="text-3xl font-display font-800 text-white mb-2">What are we scanning today?</h1>
             <p style={{ color: '#a78bca' }}>Select a focus area for better analysis accuracy</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {scanTypes.map((t) => (
              <div
                key={t.id}
                onClick={() => { setSelectedType(t.id); setStep('capture'); }}
                className="group relative rounded-2xl p-6 cursor-pointer transition-all duration-300 bg-surface-card border border-surface-border hover:border-brand-500/50 hover:bg-brand-500/5"
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-4">
                    <span className="text-3xl">{t.icon}</span>
                    <div>
                      <h3 className="font-600 text-white text-lg">{t.label}</h3>
                      <p className="text-xs" style={{ color: '#6b5a8a' }}>{t.desc}</p>
                    </div>
                  </div>
                  <ChevronRight size={20} className="text-surface-border group-hover:text-brand-400 transition-colors" />
                </div>
              </div>
            ))}
          </div>

          <div className="p-6 rounded-2xl bg-glow-500/5 border border-glow-500/20 flex gap-4">
            <Sparkles className="text-glow-400 shrink-0" size={24} />
            <div>
               <h4 className="text-sm font-600 text-white mb-1">Live Scan Beta</h4>
               <p className="text-xs leading-relaxed" style={{ color: '#a78bca' }}>
                 Want continuous monitoring? Try our Real-time Scan mode for ongoing analysis during your routine.
               </p>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-8">
          <div className="text-center">
             <h1 className="text-3xl font-display font-800 text-white mb-2">Get Your Skin Report</h1>
             <p style={{ color: '#a78bca' }}>Scan area: <span className="text-brand-400 font-600 capitalize">{selectedType.replace('_', ' ')}</span></p>
          </div>

          {error && (
            <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/20 flex gap-3 text-red-400 text-sm">
               <AlertCircle size={18} className="shrink-0 mt-0.5" />
               {error}
            </div>
          )}

          {isCameraOpen ? (
            <FaceCapture
              onCapture={(blob) => handleFileSelect(new File([blob], 'scan.jpg', { type: 'image/jpeg' }))}
              onCancel={() => setIsCameraOpen(false)}
            />
          ) : (
            <UploadDropzone
              onFileSelect={handleFileSelect}
              onCameraClick={() => setIsCameraOpen(true)}
            />
          )}

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pt-8 border-t border-surface-border">
             {[
               { icon: Search, title: 'Detailed Analysis', desc: 'AI-estimated visual indicators' },
               { icon: ShieldCheck, title: 'Private', desc: 'Data processed securely' },
               { icon: Sparkles, title: 'Personalised', desc: 'Skincare guidance for you' },
             ].map((f) => (
               <div key={f.title} className="text-center">
                  <f.icon size={20} className="text-brand-400 mx-auto mb-3" />
                  <h4 className="text-xs font-600 text-white mb-1">{f.title}</h4>
                  <p className="text-[10px]" style={{ color: '#6b5a8a' }}>{f.desc}</p>
               </div>
             ))}
          </div>
        </div>
      )}
    </div>
  )
}

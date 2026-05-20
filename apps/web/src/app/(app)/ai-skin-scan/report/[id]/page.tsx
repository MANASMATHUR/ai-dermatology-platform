'use client'

import { useEffect, useState } from 'react'
import { useParams, useRouter } from 'next/navigation'
import {
  Download, Share2, ShieldCheck, AlertTriangle, ArrowLeft, Loader2, AlertCircle
} from 'lucide-react'
import { skinAnalysisApi } from '@/lib/api/skinAnalysis'
import { getCachedScan } from '@/lib/scanCache'
import { SkinScoreCard } from '@/components/skin/SkinScoreCard'
import { AcneReportCard } from '@/components/skin/AcneReportCard'
import { PigmentationReportCard } from '@/components/skin/PigmentationReportCard'
import { AgingReportCard } from '@/components/skin/AgingReportCard'
import { RecommendationsCard } from '@/components/skin/RecommendationsCard'
import { SkinRadarChart } from '@/components/charts/SkinRadarChart'
import type { ScanHistoryEntry } from '@/types/skin'

function scoreGrade(score: number): string {
  if (score >= 90) return 'A'
  if (score >= 80) return 'B'
  if (score >= 70) return 'C'
  if (score >= 60) return 'D'
  return 'F'
}

export default function ReportPage() {
  const { id } = useParams()
  const router = useRouter()
  const [reportDoc, setReportDoc] = useState<ScanHistoryEntry | null>(null)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<string | null>(null)

  useEffect(() => {
    if (!id) return
    const requestId = id as string

    const cached = getCachedScan(requestId)
    if (cached?.scan_report) {
      setReportDoc(cached)
      setLoading(false)
      return
    }

    skinAnalysisApi
      .getReport(requestId)
      .then((res) => {
        if ('scan_report' in res && res.scan_report) {
          setReportDoc(res as ScanHistoryEntry)
        }
      })
      .catch(() => {
        setLoadError('Could not load this report. It may require sign-in or the scan was removed.')
      })
      .finally(() => setLoading(false))
  }, [id])

  if (loading) {
    return (
     <div className="flex flex-col items-center justify-center min-h-[60vh] gap-4">
        <Loader2 className="w-12 h-12 text-brand-500 animate-spin" />
        <p className="text-sm" style={{ color: '#6b5a8a' }}>Loading your report...</p>
     </div>
    )
  }

  if (!reportDoc?.scan_report) {
    return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] gap-4 text-center px-6">
      <AlertCircle className="w-12 h-12 text-red-500" />
      <h2 className="text-xl font-bold text-white">Report not found</h2>
      {loadError && <p className="text-sm max-w-md" style={{ color: '#a78bca' }}>{loadError}</p>}
      <button onClick={() => router.push('/ai-skin-scan')} className="btn-secondary">New Scan</button>
    </div>
    )
  }

  const { scan_report, asset_urls } = reportDoc
  const summary = scan_report.summary || { overall_skin_score: 0, primary_concerns: [], explanation: '' }
  const overallScore = summary.overall_skin_score ?? 0

  return (
    <div className="max-w-6xl mx-auto space-y-8 animate-fade-in">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <button onClick={() => router.back()} className="p-2 rounded-lg bg-surface-elevated/60 border border-surface-border text-white hover:bg-surface-elevated transition-colors">
            <ArrowLeft size={18} />
          </button>
          <div>
            <h1 className="text-2xl font-bold text-white">Analysis Report</h1>
            <p className="text-xs" style={{ color: '#6b5a8a' }}>
              ID: {scan_report.request_id || scan_report.scan_id}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3">
           <button type="button" className="btn-secondary py-2 px-4 text-xs" disabled>
              <Download size={14} />
              PDF
           </button>
           <button type="button" className="btn-primary py-2 px-4 text-xs" disabled>
              <Share2 size={14} />
              Share
           </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
         <div className="lg:col-span-4 rounded-3xl p-8 flex flex-col items-center justify-center text-center relative overflow-hidden"
              style={{ background: 'linear-gradient(135deg, rgba(193,68,243,0.15), rgba(34,22,66,0.8))', border: '1px solid rgba(193,68,243,0.2)' }}>
            <div className="absolute top-0 right-0 p-4 opacity-10">
               <ShieldCheck size={120} />
            </div>
            <SkinScoreCard score={Math.round(overallScore)} grade={scoreGrade(overallScore)} size="lg" />
            <h2 className="text-xl font-bold text-white mt-6 mb-2">Overall Skin Health</h2>
            <p className="text-sm" style={{ color: '#a78bca' }}>
              {summary.explanation || 'AI-estimated visual indicators based on your scan.'}
            </p>
         </div>

         <div className="lg:col-span-4 rounded-3xl overflow-hidden border border-surface-border relative bg-black/20 min-h-[240px]">
            {asset_urls?.original_image_url ? (
               <img src={asset_urls.original_image_url} alt="Scan" className="w-full h-full object-cover" />
            ) : (
               <div className="w-full h-full flex items-center justify-center text-xs text-surface-border min-h-[240px]">No image available</div>
            )}
            <div className="absolute bottom-0 inset-x-0 p-4 glass-light text-xs font-500 text-white">
               Original Capture
            </div>
         </div>

         <div className="lg:col-span-4 rounded-3xl p-6 bg-surface-card border border-surface-border">
            <h3 className="text-sm font-600 text-white mb-4">Metric Breakdown</h3>
            <SkinRadarChart data={[
               { metric: 'Acne', value: scan_report.acne?.score ?? 0 },
               { metric: 'Pigment', value: scan_report.pigmentation?.score ?? 0 },
               { metric: 'Texture', value: (summary.confidence ?? 0) * 100 },
               { metric: 'Aging', value: scan_report.aging?.wrinkle_score ?? 0 },
               { metric: 'Elasticity', value: scan_report.aging?.elasticity_score ?? 0 },
            ]} />
         </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
         {scan_report.acne && <AcneReportCard data={scan_report.acne} heatmapUrl={asset_urls?.acne_heatmap_url} />}
         {scan_report.pigmentation && <PigmentationReportCard data={scan_report.pigmentation} heatmapUrl={asset_urls?.pigmentation_heatmap_url} />}
         {scan_report.aging && <AgingReportCard data={scan_report.aging} overlayUrl={asset_urls?.aging_overlay_url} />}
      </div>

      <RecommendationsCard
        recommendations={reportDoc.recommendations}
        routine={reportDoc.routine}
      />

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
         <div className="lg:col-span-2 rounded-2xl p-6 bg-surface-card border border-surface-border">
            <h3 className="text-sm font-600 text-white mb-4">Primary Concerns</h3>
            <div className="flex flex-wrap gap-2">
               {summary.primary_concerns?.length ? summary.primary_concerns.map((concern: string) => (
                  <span key={concern} className="badge badge-orange py-2 px-4 capitalize">
                     {concern.replace(/_/g, ' ')}
                  </span>
               )) : (
                 <p className="text-xs text-surface-border">No significant concerns detected.</p>
               )}
            </div>
         </div>
         <div className="rounded-2xl p-6 bg-glow-500/5 border border-glow-500/20">
            <div className="flex items-center gap-2 text-glow-400 mb-2">
               <AlertTriangle size={16} />
               <h4 className="text-xs font-bold uppercase">Medical Disclaimer</h4>
            </div>
            <p className="text-[11px] leading-relaxed" style={{ color: '#a78bca' }}>
               {scan_report.disclaimer || 'AI-estimated visual indicators only. Not a medical diagnosis. Consult a dermatologist for medical concerns.'}
            </p>
         </div>
      </div>
    </div>
  )
}

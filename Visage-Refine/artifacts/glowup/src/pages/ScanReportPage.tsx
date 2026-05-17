import React, { useEffect, useMemo, useState } from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import ScoreRing from '@/components/ScoreRing';
import MetricBar from '@/components/MetricBar';
import { Download, Share2, AlertCircle, ArrowLeft } from 'lucide-react';
import { useToast } from '@/hooks/use-toast';
import { useAppContext } from '@/contexts/AppContext';
import { getScanReport } from '@/lib/api';
import { API_BASE_URL } from '@/lib/env';
import { NormalizedAsset, NormalizedMetric, normalizeScanReport, numericScore } from '@/lib/scanReportAdapter';
import { useLocation } from 'wouter';

const readSessionReport = (): unknown | null => {
  try {
    const value = window.sessionStorage.getItem('glowup_latest_scan_report');
    return value ? JSON.parse(value) : null;
  } catch {
    return null;
  }
};

export const resolveAssetUrl = (value: string): string => {
  const trimmed = value.trim();
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  const base = API_BASE_URL.replace(/\/+$/, '');
  const path = trimmed.replace(/^\/+/, '');
  return `${base}/${path}`;
};

const formatScore = (value: number | string | null | undefined): string => {
  if (value === null || value === undefined || value === '') return 'Not available';
  return String(value);
};

const formatStatus = (value: unknown): string | null => {
  if (typeof value === 'string' && value.trim()) return value.trim();
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  return null;
};

const formatMethod = (value: unknown): string | null => {
  if (typeof value !== 'string' || !value.trim()) return null;
  return value.trim().replace(/_/g, ' ');
};

const getSectionSummary = (section: NormalizedMetric, fallback: string): string =>
  section.summary?.trim() || fallback;

const statusBadgeClass = (status: string | null): string => {
  switch (status?.toLowerCase()) {
    case 'success':
      return 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/20';
    case 'quality_rejected':
    case 'failed':
    case 'internal_error':
      return 'bg-destructive/10 text-destructive border-destructive/20';
    case 'unknown':
      return 'bg-muted text-muted-foreground border-border';
    default:
      return 'bg-muted text-muted-foreground border-border';
  }
};

const StatusBadge = ({ status }: { status: string | null }) => {
  if (!status) return null;
  return (
    <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider ${statusBadgeClass(status)}`}>
      {status}
    </span>
  );
};

const metricColor = (score: number | null) => {
  if (score === null) return 'bg-muted-foreground';
  if (score >= 75) return 'bg-emerald-500';
  if (score >= 45) return 'bg-amber-500';
  return 'bg-blue-500';
};

const MetricCard = ({ metric }: { metric: NormalizedMetric }) => {
  const numeric = numericScore(metric.score);
  const status = formatStatus(metric.status);
  const method = formatMethod(metric.method);
  const confidence = typeof (metric.raw as Record<string, unknown> | null)?.confidence === 'number'
    ? (metric.raw as Record<string, unknown>).confidence as number
    : null;
  const isFallback = Boolean(method && /fallback|heuristic|opencv|classical/i.test(method));
  const lowConfidence = confidence !== null && confidence < 0.55;

  return (
    <div className="bg-card border border-card-border p-6 rounded-3xl">
      {numeric === null ? (
        <div className="w-full">
          <div className="flex justify-between items-end mb-2 gap-3">
            <span className="text-sm font-medium">{metric.label}</span>
            <div className="flex flex-col items-end gap-1 text-right">
              <span className="text-sm font-bold">{formatScore(metric.score)}</span>
              <StatusBadge status={status} />
            </div>
          </div>
          <div className="h-2 w-full bg-muted rounded-full" />
        </div>
      ) : (
        <MetricBar
          label={metric.label}
          value={numeric}
          status={undefined}
          colorClass={metricColor(numeric)}
        />
      )}
      <div className="mt-4 flex flex-wrap items-center gap-2">
        {numeric !== null && <StatusBadge status={status} />}
        {method && <span className="text-[11px] text-muted-foreground">{method}</span>}
        {isFallback && <span className="rounded-full bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-700 dark:text-amber-300">Fallback estimate</span>}
        {confidence !== null && <span className="text-[11px] text-muted-foreground">Confidence {Math.round(confidence * 100)}%</span>}
      </div>
      {lowConfidence && <p className="mt-2 text-xs text-amber-700 dark:text-amber-300">Low confidence - retake with better lighting.</p>}
      <p className="text-xs text-muted-foreground mt-3 leading-relaxed">
        {getSectionSummary(metric, 'Backend did not provide a summary for this section.')}
      </p>
    </div>
  );
};

const hasMetricData = (metric: NormalizedMetric): boolean =>
  metric.score !== null || Boolean(metric.status) || Boolean(metric.method) || metric.summary !== 'Backend did not provide a summary for this section.';

const AssetGroup = ({ title, assets }: { title: string; assets: NormalizedAsset[] }) => {
  if (!assets.length) return null;

  return (
    <section>
      <h3 className="font-serif text-xl mb-4">{title}</h3>
      <div className="grid sm:grid-cols-2 gap-4">
        {assets.map((asset) => {
          const url = resolveAssetUrl(asset.url);
          return (
            <div key={`${asset.label}-${asset.url}`} className="bg-card border border-card-border rounded-3xl p-4">
              <div className="aspect-video rounded-2xl overflow-hidden bg-muted border border-border">
                <img src={url} alt={asset.label} className="h-full w-full object-contain" />
              </div>
              <div className="mt-3 flex items-center justify-between gap-3">
                <p className="text-sm font-medium truncate">{asset.label.replace(/_/g, ' ')}</p>
                <a href={url} target="_blank" rel="noreferrer" className="text-sm font-medium text-primary hover:underline">
                  Open
                </a>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};

export default function ScanReportPage() {
  const { toast } = useToast();
  const [, setLocation] = useLocation();
  const { latestScan, latestScanId, setLatestScanResult } = useAppContext();
  const [storedReport] = useState<unknown | null>(() => readSessionReport());
  const [remoteRawReport, setRemoteRawReport] = useState<unknown | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const baseRawReport = latestScan ?? storedReport;
  const report = useMemo(
    () => baseRawReport || remoteRawReport ? normalizeScanReport(remoteRawReport ?? baseRawReport) : null,
    [baseRawReport, remoteRawReport],
  );
  const effectiveScanId = latestScanId || report?.scanId || report?.requestId || null;

  useEffect(() => {
    if (!effectiveScanId) return;
    let isMounted = true;
    setIsLoading(true);
    void getScanReport(effectiveScanId).then(result => {
      if (!isMounted) return;
      if (result.ok) {
        setRemoteRawReport(result.data);
        setLatestScanResult(result.data);
      } else if (result.code !== 'report_endpoint_unavailable') {
        setError(result.message);
      }
    }).finally(() => {
      if (isMounted) setIsLoading(false);
    });
    return () => {
      isMounted = false;
    };
  }, [effectiveScanId, setLatestScanResult]);

  const metrics = useMemo(
    () => {
      if (!report) return [];
      return [
        report.acne,
        report.pigmentation,
        report.oiliness,
        report.dryness,
        report.redness,
        report.pores,
        report.aging,
        report.skinTone,
      ].filter(hasMetricData);
    },
    [report],
  );

  const handleDownload = () => {
    toast({
      title: 'Export not available',
      description: 'PDF export is not connected yet.',
    });
  };

  if (!report) {
    return (
      <AppLayout>
        <SEO title="Skin Scan Report" noIndex={true} />
        <div className="p-6 md:p-10 max-w-3xl mx-auto min-h-[calc(100vh-80px)] flex flex-col items-center justify-center text-center">
          <AlertCircle size={42} className="text-muted-foreground mb-4" />
          <h1 className="font-serif text-3xl mb-3">No scan report available</h1>
          <p className="text-muted-foreground mb-8">Upload a skin image to generate AI-estimated visual indicators.</p>
          <button onClick={() => setLocation('/scan')} className="bg-primary text-primary-foreground px-6 py-3 rounded-xl font-medium inline-flex items-center gap-2">
            <ArrowLeft size={18} /> Back to scan
          </button>
        </div>
      </AppLayout>
    );
  }

  const scanFailed = report.success === false || Boolean(report.rejectionType);
  const overallScore = numericScore(report.overall.score);
  const backendStatus = formatStatus(report.status) || (report.success === true ? 'success' : 'unknown');
  const overallMethod = formatMethod(report.overall.method);
  const isLiveScan = report.scanType === 'live_multi_angle';
  const coverageScore = numericScore(report.coverage?.coverage_score);

  if (scanFailed) {
    return (
      <AppLayout>
        <SEO title="Skin Scan Report" noIndex={true} />
        <div className="p-6 md:p-10 max-w-3xl mx-auto min-h-[calc(100vh-80px)] flex flex-col justify-center">
          <div className="bg-card border border-card-border rounded-3xl p-8">
            <AlertCircle size={38} className="text-destructive mb-4" />
            <h1 className="font-serif text-3xl mb-3">Scan could not be completed</h1>
            <p className="text-sm text-muted-foreground mb-6">
              {report.message || 'The backend did not complete this scan.'}
            </p>
            <div className="space-y-2 text-sm">
              {report.rejectionType && <p><span className="font-medium">Rejection type:</span> {report.rejectionType}</p>}
              {report.reasonCodes.length > 0 && <p><span className="font-medium">Reason codes:</span> {report.reasonCodes.join(', ')}</p>}
              {report.requestId && <p><span className="font-medium">Request ID:</span> {report.requestId}</p>}
              <p className="flex items-center gap-2"><span className="font-medium">Backend status:</span> <StatusBadge status={backendStatus} /></p>
            </div>
            <p className="text-xs text-muted-foreground mt-6">{report.disclaimer}</p>
            <button onClick={() => setLocation('/scan')} className="mt-8 bg-primary text-primary-foreground px-6 py-3 rounded-xl font-medium inline-flex items-center gap-2">
              <ArrowLeft size={18} /> Back to scan
            </button>
          </div>
        </div>
      </AppLayout>
    );
  }

  return (
    <AppLayout>
      <SEO title="Skin Scan Report" noIndex={true} />
      <div className="p-6 md:p-10 max-w-5xl mx-auto space-y-10 pb-20">
        <header className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-border">
          <div>
            <h1 className="font-serif text-3xl mb-1">Skin Scan Report</h1>
            <p className="text-muted-foreground text-sm">
              {isLiveScan ? 'Live multi-angle scan' : 'Single photo scan'} · Generated on {new Date(report.generatedAt).toLocaleDateString()}
            </p>
            <div className="mt-2 flex items-center gap-2 text-xs text-muted-foreground">
              <span>Backend status:</span>
              <StatusBadge status={backendStatus} />
            </div>
            <p className="text-xs text-muted-foreground mt-2">{report.disclaimer}</p>
          </div>
          <div className="flex gap-3">
            <button className="p-2.5 rounded-xl border border-border hover:bg-muted transition-colors">
              <Share2 size={18} className="text-foreground" />
            </button>
            <button
              onClick={handleDownload}
              className="flex items-center gap-2 px-5 py-2.5 bg-primary text-primary-foreground rounded-xl font-medium text-sm hover:opacity-90 transition-opacity"
            >
              <Download size={18} />
              Export PDF
            </button>
            <button
              onClick={() => setLocation('/scan')}
              className="flex items-center gap-2 px-5 py-2.5 border border-border rounded-xl font-medium text-sm hover:bg-muted transition-colors"
            >
              Retake scan
            </button>
          </div>
        </header>

        {isLiveScan && (
          <section className="grid gap-4 md:grid-cols-3">
            <div className="rounded-3xl border border-card-border bg-card p-5">
              <p className="text-xs uppercase tracking-[0.16em] text-muted-foreground">Frames used</p>
              <p className="mt-2 text-2xl font-semibold">{report.framesUsed ?? 'Not available'}</p>
            </div>
            <div className="rounded-3xl border border-card-border bg-card p-5">
              <p className="text-xs uppercase tracking-[0.16em] text-muted-foreground">Frames rejected</p>
              <p className="mt-2 text-2xl font-semibold">{report.framesRejected ?? 'Not available'}</p>
            </div>
            <div className="rounded-3xl border border-card-border bg-card p-5">
              <p className="text-xs uppercase tracking-[0.16em] text-muted-foreground">Coverage score</p>
              <p className="mt-2 text-2xl font-semibold">{coverageScore ?? 'Not available'}</p>
            </div>
          </section>
        )}

        <div className="grid lg:grid-cols-12 gap-8">
          <div className="lg:col-span-4 bg-card border border-card-border p-8 rounded-3xl flex flex-col items-center justify-center text-center">
            <h3 className="font-serif text-xl mb-8">Overall Health</h3>
            {overallScore === null ? (
              <div className="w-[220px] h-[220px] rounded-full border border-muted flex items-center justify-center text-center px-8">
                <span className="text-sm font-medium text-muted-foreground">Not available</span>
              </div>
            ) : (
              <ScoreRing score={overallScore} size={220} strokeWidth={12} color="var(--color-primary)" />
            )}
            <div className="mt-8 flex flex-wrap justify-center items-center gap-2">
              <span className="px-4 py-2 bg-muted text-muted-foreground rounded-full font-medium text-sm">
                {formatScore(report.overall.score)}
              </span>
              <StatusBadge status={formatStatus(report.overall.status)} />
            </div>
            {overallMethod && <p className="text-[11px] text-muted-foreground mt-3">{overallMethod}</p>}
            <p className="text-xs text-muted-foreground mt-4 leading-relaxed">
              {getSectionSummary(report.overall, 'Backend did not provide an overall score.')}
            </p>
          </div>

          <div className="lg:col-span-8 grid sm:grid-cols-2 gap-4">
            {metrics.map(metric => <MetricCard key={metric.label} metric={metric} />)}
          </div>
        </div>

        <div className="bg-primary/5 border border-primary/20 p-8 rounded-3xl">
          <div className="flex items-start gap-4">
            <div className="p-3 bg-primary/10 rounded-2xl shrink-0">
              <AlertCircle size={24} className="text-primary" />
            </div>
            <div>
              <h3 className="font-medium text-lg mb-2 text-primary-foreground dark:text-primary">AI-estimated Assessment</h3>
              <p className="text-sm leading-relaxed text-foreground/80 dark:text-foreground/90">
                {isLoading ? 'Refreshing report from backend...' : error || report.overall.summary}
              </p>
              {report.reasonCodes.length > 0 && (
                <p className="text-xs text-muted-foreground mt-3">Quality reason codes: {report.reasonCodes.join(', ')}</p>
              )}
            </div>
          </div>
        </div>

        {(report.masks.length > 0 || report.heatmaps.length > 0) && (
          <div className="grid md:grid-cols-2 gap-6">
            <AssetGroup title="Masks" assets={report.masks} />
            <AssetGroup title="Heatmaps" assets={report.heatmaps} />
          </div>
        )}

        <div>
          <h3 className="font-serif text-xl mb-4">Recommendations</h3>
          {report.recommendations.length > 0 ? (
            <div className="grid md:grid-cols-2 gap-4">
              {report.recommendations.map((recommendation, index) => (
                <div key={`${index}-${recommendation}`} className="bg-card border border-card-border p-5 rounded-2xl text-sm text-muted-foreground">
                  {recommendation}
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">
              No recommendation cards were returned by the backend yet. Complete the recommendation/routine module to populate this section.
            </p>
          )}
        </div>

        {(import.meta.env.DEV || report.raw) && (
          <details className="bg-card border border-card-border rounded-2xl p-5">
            <summary className="cursor-pointer text-sm font-medium">
              {import.meta.env.DEV ? 'Raw backend response' : 'Show technical details'}
            </summary>
            <pre className="mt-4 max-h-96 overflow-auto rounded-xl bg-muted p-4 text-xs">
              {JSON.stringify(report.raw, null, 2)}
            </pre>
          </details>
        )}
      </div>
    </AppLayout>
  );
}

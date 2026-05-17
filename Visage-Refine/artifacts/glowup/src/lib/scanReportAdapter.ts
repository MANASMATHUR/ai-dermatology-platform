export interface NormalizedMetric {
  label: string;
  score?: number | string | null;
  status: string | null;
  method: string | null;
  summary: string;
  details?: unknown;
  raw?: unknown;
}

export interface NormalizedAsset {
  label: string;
  url: string;
}

export interface NormalizedScanReport {
  scanId: string | null;
  requestId: string | null;
  generatedAt: string;
  disclaimer: string;
  success: boolean | null;
  status: string | null;
  message: string | null;
  rejectionType: string | null;
  reasonCodes: string[];
  scanType: string | null;
  framesUsed: number | null;
  framesRejected: number | null;
  coverage: Record<string, unknown> | null;
  overall: NormalizedMetric;
  acne: NormalizedMetric;
  pigmentation: NormalizedMetric;
  oiliness: NormalizedMetric;
  dryness: NormalizedMetric;
  redness: NormalizedMetric;
  pores: NormalizedMetric;
  aging: NormalizedMetric;
  skinTone: NormalizedMetric;
  imageQuality: NormalizedMetric;
  face: unknown;
  faceDetection: NormalizedMetric;
  recommendations: string[];
  masks: NormalizedAsset[];
  heatmaps: NormalizedAsset[];
  raw: unknown;
}

const DEFAULT_DISCLAIMER = 'AI-estimated visual indicators only. Not a medical diagnosis.';
const MISSING_SUMMARY = 'Backend did not provide a summary for this section.';
const ACNE_SUCCESS_MISSING_SCORE_SUMMARY =
  'Backend completed acne analysis but did not provide a numeric score.';
const SKIN_TONE_ESTIMATE_SUMMARY =
  'Backend returned a calibrated color estimate. Use this only as a visual estimate, not as a medical or diagnostic result.';
const FRONTEND_OVERALL_SUMMARY = 'Frontend summary from available backend scores';

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value);

const asRecord = (value: unknown): Record<string, unknown> | null => (isRecord(value) ? value : null);

const toText = (value: unknown): string | null => {
  if (typeof value === 'string' && value.trim()) return value.trim();
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  return null;
};

const firstValue = (records: Array<Record<string, unknown> | null | undefined>, keys: string[]): unknown => {
  for (const record of records) {
    if (!record) continue;
    for (const key of keys) {
      const value = record[key];
      if (value !== undefined && value !== null) return value;
    }
  }
  return undefined;
};

const firstText = (records: Array<Record<string, unknown> | null | undefined>, keys: string[]): string | null => {
  const value = firstValue(records, keys);
  return toText(value);
};

const findRecord = (
  source: Record<string, unknown>,
  keys: string[],
  containers: Array<Record<string, unknown> | null> = [],
): Record<string, unknown> | null => {
  for (const key of keys) {
    const direct = asRecord(source[key]);
    if (direct) return direct;
  }
  for (const container of containers) {
    if (!container) continue;
    for (const key of keys) {
      const value = asRecord(container[key]);
      if (value) return value;
    }
  }
  return null;
};

export const numericScore = (value: unknown): number | null => {
  const numeric = typeof value === 'number' ? value : typeof value === 'string' ? Number(value) : NaN;
  if (!Number.isFinite(numeric)) return null;
  const normalized = numeric > 0 && numeric <= 1 ? numeric * 100 : numeric;
  return Math.max(0, Math.min(100, Math.round(normalized)));
};

const extractScore = (record: Record<string, unknown>): number | string | null => {
  const score = firstValue([record], [
    'score',
    'severity_score',
    'overall_score',
    'affected_area_percent',
    'percentage',
    'risk_score',
    'quality_score',
    'value',
  ]);
  if (typeof score === 'number') return numericScore(score);
  if (typeof score === 'string' && score.trim()) {
    const numeric = numericScore(score);
    return numeric ?? score.trim();
  }
  return null;
};

const extractSummary = (record: Record<string, unknown>): string | null => {
  return (
    firstText([record], ['summary', 'message', 'description', 'explanation', 'assessment', 'notes', 'verdict', 'finding']) ||
    null
  );
};

const extractStatus = (record: Record<string, unknown>): string | null =>
  firstText([record], ['status', 'severity', 'severity_label', 'grade', 'level', 'estimate', 'report_status']);

const extractMethod = (record: Record<string, unknown>): string | null =>
  firstText([record], ['method', 'analysis_method', 'model', 'source', 'algorithm']);

const statusFromScore = (score: number): string => {
  if (score <= 30) return 'low';
  if (score <= 60) return 'moderate';
  return 'high';
};

const normalizeMetric = (label: string, raw: unknown, fallbackSummary = MISSING_SUMMARY): NormalizedMetric => {
  const record = asRecord(raw) || {};
  const score = extractScore(record);
  const summary = extractSummary(record);
  return {
    label,
    score,
    status: extractStatus(record),
    method: extractMethod(record),
    summary: summary || fallbackSummary,
    details: firstValue([record], ['details', 'regions', 'region_scores', 'detections', 'scores', 'debug']),
    raw,
  };
};

const normalizeAcneMetric = (raw: unknown): NormalizedMetric => {
  const metric = normalizeMetric('Acne visual indicators', raw);
  if ((metric.score === null || metric.score === undefined) && metric.status === 'success') {
    return {
      ...metric,
      summary: extractSummary(asRecord(raw) || {}) || ACNE_SUCCESS_MISSING_SCORE_SUMMARY,
      details: metric.details ?? firstValue([asRecord(raw)], ['detections', 'severity', 'lesion_count', 'acne_count']),
    };
  }
  return metric;
};

const normalizeSkinToneMetric = (raw: unknown): NormalizedMetric => {
  const metric = normalizeMetric('Skin tone estimate', raw);
  if (!extractSummary(asRecord(raw) || {}) && (metric.score !== null || metric.method)) {
    return { ...metric, summary: SKIN_TONE_ESTIMATE_SUMMARY };
  }
  return metric;
};

const normalizeOverallMetric = (raw: unknown, sections: NormalizedMetric[]): NormalizedMetric => {
  const record = asRecord(raw) || {};
  const metric = normalizeMetric('Overall Health', raw);
  const hasBackendOverall = firstValue([record], ['score', 'overall_score', 'value']) !== undefined;
  if (hasBackendOverall || metric.score !== null) return metric;

  const scores = sections
    .map((section) => numericScore(section.score))
    .filter((score): score is number => score !== null);
  if (!scores.length) return metric;

  const aggregate = Math.round(scores.reduce((sum, score) => sum + score, 0) / scores.length);
  return {
    ...metric,
    score: aggregate,
    status: statusFromScore(aggregate),
    method: 'frontend_available_score_average',
    summary: FRONTEND_OVERALL_SUMMARY,
  };
};

const normalizeAssets = (raw: unknown): NormalizedAsset[] => {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw.flatMap((item, index) => {
      if (typeof item === 'string' && item.trim()) return [{ label: `Asset ${index + 1}`, url: item }];
      if (isRecord(item)) {
        const url = toText(item.url || item.href || item.path);
        if (!url) return [];
        return [{ label: toText(item.label || item.name || item.type) || `Asset ${index + 1}`, url }];
      }
      return [];
    });
  }
  if (isRecord(raw)) {
    return Object.entries(raw).flatMap(([label, value]) => {
      const url = toText(value);
      return url ? [{ label, url }] : [];
    });
  }
  return [];
};

const uniqueAssets = (assets: NormalizedAsset[]): NormalizedAsset[] => {
  const seen = new Set<string>();
  return assets.filter((asset) => {
    const key = `${asset.label}:${asset.url}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
};

const normalizeRecommendations = (...values: unknown[]): string[] => {
  const out: string[] = [];
  for (const raw of values) {
    if (Array.isArray(raw)) {
      for (const item of raw) {
        const text = typeof item === 'string'
          ? item.trim()
          : isRecord(item)
            ? toText(item.title || item.text || item.message || item.recommendation || item.summary)
            : null;
        if (text) out.push(text);
      }
    } else {
      const text = toText(raw);
      if (text) out.push(text);
    }
  }
  return Array.from(new Set(out));
};

const collectReasonCodes = (value: unknown): string[] => {
  if (!value) return [];
  if (typeof value === 'string' && value.trim()) return [value.trim()];
  if (Array.isArray(value)) return value.flatMap(collectReasonCodes);
  if (isRecord(value)) {
    return [
      toText(value.reason_code),
      toText(value.code),
      toText(value.type),
      toText(value.msg),
    ].filter(Boolean) as string[];
  }
  return [];
};

export const normalizeScanReport = (input: unknown): NormalizedScanReport => {
  const source = asRecord(input) || {};
  const scanReport = asRecord(source.scan_report);
  const result = asRecord(source.result);
  const report = asRecord(source.report);
  const analysis = asRecord(source.analysis);
  const containers = [scanReport, result, report, analysis];

  const summary = findRecord(source, ['summary'], containers);
  const imageQuality = findRecord(source, ['image_quality', 'quality'], containers);
  const face = findRecord(source, ['face', 'face_detection'], containers);
  const acne = findRecord(source, ['acne', 'acne_analysis', 'acne_report'], containers);
  const pigmentation = findRecord(source, ['pigmentation', 'pigmentation_analysis', 'pigmentation_report'], containers);
  const oiliness = findRecord(source, ['oiliness', 'oiliness_analysis', 'oiliness_report'], containers);
  const dryness = findRecord(source, ['dryness', 'dryness_analysis', 'dryness_report'], containers);
  const redness = findRecord(source, ['redness', 'redness_analysis', 'redness_report'], containers);
  const pores = findRecord(source, ['pores', 'pores_texture', 'pore_analysis', 'pore_report'], containers);
  const aging = findRecord(source, ['aging', 'aging_analysis', 'fine_lines', 'wrinkle_analysis', 'wrinkle_report'], containers);
  const skinTone = findRecord(source, ['skin_tone', 'skin_tone_analysis', 'tone', 'skin_tone_report'], containers);

  const overallRaw = {
    ...(summary || findRecord(source, ['overall', 'overall_health'], containers) || {}),
    score: firstValue([source, scanReport], ['overall_score']),
    status: firstValue([source, scanReport], ['overall_label', 'status']),
    summary: firstValue([source, scanReport], ['message']),
  };
  const acneMetric = normalizeAcneMetric(acne);
  const pigmentationMetric = normalizeMetric('Pigmentation visual indicators', pigmentation);
  const oilinessMetric = normalizeMetric('Oiliness visual indicators', oiliness);
  const drynessMetric = normalizeMetric('Dryness/barrier visual indicators', dryness);
  const rednessMetric = normalizeMetric('Redness visual indicators', redness);
  const poresMetric = normalizeMetric('Pores/texture visual indicators', pores);
  const agingMetric = normalizeMetric('Fine-line visual indicators', aging);
  const skinToneMetric = normalizeSkinToneMetric(skinTone);
  const directMasks = normalizeAssets(firstValue([source, scanReport], ['masks', 'mask_urls']));
  const directHeatmaps = normalizeAssets(firstValue([source, scanReport], ['heatmaps', 'heatmap_urls']));
  const visualOutputs = normalizeAssets(firstValue([source, scanReport], ['artifacts', 'visual_outputs']));
  const visualMasks = visualOutputs.filter((asset) => asset.label.toLowerCase().includes('mask'));
  const visualHeatmaps = visualOutputs.filter((asset) => asset.label.toLowerCase().includes('heatmap'));

  const requestId = firstText([source, scanReport], ['request_id']);
  const scanId = firstText([source, scanReport], ['scan_id', 'id']) || requestId;
  const generatedAt = firstText([source, scanReport], ['generated_at', 'created_at', 'date']) || new Date().toISOString();
  const reasonCodes = Array.from(new Set([
    ...collectReasonCodes(source.reason_codes),
    ...collectReasonCodes(scanReport?.reason_codes),
    ...collectReasonCodes(imageQuality?.reason_codes),
  ]));

  return {
    scanId,
    requestId,
    generatedAt,
    disclaimer: firstText([source, scanReport], ['disclaimer']) || DEFAULT_DISCLAIMER,
    success: typeof source.success === 'boolean' ? source.success : typeof scanReport?.success === 'boolean' ? scanReport.success : null,
    status: firstText([source, scanReport], ['status']),
    message: firstText([source, scanReport], ['message', 'reason', 'error']),
    rejectionType: firstText([source, scanReport], ['rejection_type', 'rejection_reason']),
    reasonCodes,
    scanType: firstText([source, scanReport], ['scan_type']),
    framesUsed: numericScore(firstValue([source, scanReport], ['frames_used'])),
    framesRejected: numericScore(firstValue([source, scanReport], ['frames_rejected'])),
    coverage: asRecord(firstValue([source, scanReport], ['coverage'])),
    overall: normalizeOverallMetric(overallRaw, [acneMetric, pigmentationMetric, oilinessMetric, drynessMetric, rednessMetric, poresMetric, agingMetric, skinToneMetric]),
    acne: acneMetric,
    pigmentation: pigmentationMetric,
    oiliness: oilinessMetric,
    dryness: drynessMetric,
    redness: rednessMetric,
    pores: poresMetric,
    aging: agingMetric,
    skinTone: skinToneMetric,
    imageQuality: normalizeMetric('Image quality', imageQuality),
    face,
    faceDetection: normalizeMetric('Face detection', face),
    recommendations: normalizeRecommendations(
      source.recommendations,
      source.routine_recommendations,
      report?.recommendations,
      result?.recommendations,
      scanReport?.recommended_next_steps,
    ),
    masks: uniqueAssets([...directMasks, ...visualMasks]),
    heatmaps: uniqueAssets([...directHeatmaps, ...visualHeatmaps]),
    raw: input,
  };
};

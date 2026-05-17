import React, { useState } from 'react';
import { useLocation } from 'wouter';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import ScanStageLoader from '@/components/ScanStageLoader';
import LiveSkinScanCamera from '@/components/LiveSkinScanCamera';
import { Camera, Upload, ShieldCheck, Sparkles } from 'lucide-react';
import { analyzeSkin, type ApiError } from '@/lib/api';
import { ENABLE_MOCKS } from '@/lib/env';
import { useAppContext } from '@/contexts/AppContext';

export default function ScanPage() {
  const [, setLocation] = useLocation();
  const { profile, setLatestScan, setLatestScanId, setLatestScanResult } = useAppContext();
  const [state, setState] = useState<'upload' | 'analyzing' | 'complete'>('upload');
  const [scanMode, setScanMode] = useState<'upload' | 'live'>('upload');
  const [error, setError] = useState<ScanError | null>(null);
  const [selectedFileName, setSelectedFileName] = useState<string | null>(null);

  const rejectionMessages: Record<string, string> = {
    no_face: 'No clear face detected. Upload a front-facing selfie.',
    face_not_visible: 'No clear face detected. Upload a front-facing selfie.',
    multiple_faces: 'Multiple faces detected. Upload one face only.',
    insufficient_frames: 'Capture at least front, left, and right frames.',
    insufficient_angles: 'Capture usable front, slight-left, and slight-right frames.',
    no_usable_front_frame: 'No usable front-facing frame was captured. Retake the front angle.',
    pose_not_detected: 'Face pose could not be confirmed. Retake with your face inside the guide.',
    image_quality: 'Image quality did not pass. Use a real selfie with good lighting.',
    quality_rejected: 'Image quality did not pass. Use a real selfie with good lighting.',
    blurry: 'Image is too blurry. Retake with a steady camera.',
    extreme_blur: 'Image is too blurry. Retake with a steady camera.',
    low_light: 'Lighting is too low. Retake in brighter light.',
    too_dark: 'Lighting is too low. Retake in brighter light.',
    image_decode_failed: 'We could not read this image. Try exporting it as a standard JPG or PNG.',
    decode_failed: 'We could not read this image. Try exporting it as a standard JPG or PNG.',
    unsupported_file_type: 'Please upload JPG, PNG, or WebP.',
    invalid_content_type: 'Please upload JPG, PNG, or WebP.',
    content_type_mismatch: 'Please upload JPG, PNG, or WebP.',
    extension_mismatch: 'Please upload JPG, PNG, or WebP.',
  };

  type ScanError = {
    message: string;
    reasonMessages: string[];
    requestId?: string;
  };

  const toScanError = (message: string, reasonMessages: string[] = [], requestId?: string): ScanError => ({
    message,
    reasonMessages,
    requestId,
  });

  const unique = (values: string[]): string[] => Array.from(new Set(values.filter(Boolean)));

  const friendlyReason = (reason: string): string => {
    const normalized = reason.trim();
    return rejectionMessages[normalized] || normalized.replace(/_/g, ' ');
  };

  const formatApiError = (apiError: ApiError): ScanError => {
    const reasons = unique([
      ...(apiError.reasonCodes || []),
      apiError.rejectionType || '',
      rejectionMessages[apiError.code] ? apiError.code : '',
    ]);
    const reasonMessages = unique(reasons.map(friendlyReason));
    const mappedMessage =
      (apiError.rejectionType && rejectionMessages[apiError.rejectionType]) ||
      reasons.map((reason) => rejectionMessages[reason]).find(Boolean) ||
      apiError.message;
    return toScanError(mappedMessage, reasonMessages, apiError.requestId);
  };

  const asRecord = (value: unknown): Record<string, unknown> | null =>
    value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : null;

  const textValue = (value: unknown): string | null =>
    typeof value === 'string' && value.trim() ? value.trim() : null;

  const scanIdFromResponse = (response: unknown): string | null => {
    const record = asRecord(response);
    if (!record) return null;
    return textValue(record.scan_id) || textValue(record.request_id) || textValue(record.id);
  };

  const persistScanResponse = (response: unknown) => {
    const scanId = scanIdFromResponse(response);
    setLatestScan(response);
    setLatestScanId(scanId);
    try {
      window.sessionStorage.setItem('glowup_latest_scan_report', JSON.stringify(response));
      if (scanId) {
        window.sessionStorage.setItem('glowup_latest_scan_id', scanId);
      } else {
        window.sessionStorage.removeItem('glowup_latest_scan_id');
      }
    } catch (storageError) {
      console.warn('Could not persist latest scan response:', storageError);
    }
  };

  const validateImage = (file: File): ScanError | null => {
    const allowedTypes = ['image/jpeg', 'image/jpg', 'image/pjpeg', 'image/png', 'image/webp'];
    const allowedExtensions = /\.(jpe?g|png|webp)$/i;
    if (!allowedTypes.includes(file.type) && !allowedExtensions.test(file.name)) {
      return toScanError(rejectionMessages.unsupported_file_type, [rejectionMessages.unsupported_file_type]);
    }
    if (file.size > 10 * 1024 * 1024) {
      return toScanError('Please upload an image smaller than 10 MB.');
    }
    return null;
  };

  const runAnalysis = async (file: File) => {
    setError(null);
    setSelectedFileName(file.name);
    const validationError = validateImage(file);
    if (validationError) {
      setError(validationError);
      return;
    }

    setState('analyzing');

    if (ENABLE_MOCKS) {
      const mockScan = {
        scan_id: `mock-${Date.now()}`,
        image_quality: { score: 86, status: 'Good', summary: 'Mock scan enabled for local UI development.' },
        acne_analysis: { score: 34, status: 'Mild', summary: 'AI-estimated visual indicators show mild congestion.' },
        pigmentation_analysis: { score: 22, status: 'Low', summary: 'Limited visible pigmentation variation in the mock result.' },
        aging_analysis: { score: 18, status: 'Low', summary: 'Fine-line visual indicators are low in the mock result.' },
        skin_tone_analysis: { estimate: 'Medium', summary: 'Mock skin tone estimate.' },
        recommendations: ['Use broad-spectrum sunscreen daily.', 'Consult a dermatologist for medical concerns.'],
      };
      setLatestScanResult(mockScan);
      persistScanResponse(mockScan);
      setLocation('/scan/report');
      return;
    }

    const result = await analyzeSkin(file);
    if (!result.ok) {
      setError(formatApiError(result));
      setState('upload');
      return;
    }

    const reason = result.data.rejection_reason || result.data.reason || result.data.status;
    if (typeof reason === 'string' && rejectionMessages[reason]) {
      setError(toScanError(rejectionMessages[reason], [rejectionMessages[reason]]));
      setState('upload');
      return;
    }

    persistScanResponse(result.data);
    setLatestScanResult(result.data);
    setState('complete');
    setLocation('/scan/report');
  };

  const handleLiveScanComplete = (response: unknown) => {
    persistScanResponse(response);
    setLatestScanResult(response);
    setState('complete');
    setLocation('/scan/report');
  };

  const liveScanMetadata = {
    scan_type: 'live_multi_angle',
    user_profile: {
      skin_type: profile.skinType || 'unknown',
      concerns: profile.concerns || [],
      climate: profile.climate || 'unknown',
    },
  };

  return (
    <AppLayout>
      <SEO title="AI Skin Scan" noIndex={true} />
      <div className="p-6 md:p-10 max-w-4xl mx-auto min-h-[calc(100vh-80px)] flex flex-col justify-center">
        
        {state === 'upload' && (
          <div className="animate-in fade-in duration-500">
            <div className="text-center mb-10">
              <h1 className="font-serif text-4xl mb-3">Skin Analysis</h1>
              <p className="text-muted-foreground">Upload a clear selfie or use a multi-angle live scan for AI-estimated visual indicators.</p>
            </div>

            <div className="mb-6 grid gap-3 sm:grid-cols-2">
              <button
                onClick={() => {
                  setScanMode('upload');
                  setError(null);
                }}
                className={`rounded-2xl border p-5 text-left transition-colors ${
                  scanMode === 'upload' ? 'border-primary bg-primary/10' : 'border-card-border bg-card hover:bg-muted'
                }`}
              >
                <Upload size={22} className="mb-3 text-primary" />
                <p className="font-medium">Upload photo</p>
                <p className="mt-1 text-sm text-muted-foreground">Use an existing JPG, PNG, or WebP selfie.</p>
              </button>
              <button
                onClick={() => {
                  setScanMode('live');
                  setError(null);
                }}
                className={`rounded-2xl border p-5 text-left transition-colors ${
                  scanMode === 'live' ? 'border-primary bg-primary/10' : 'border-card-border bg-card hover:bg-muted'
                }`}
              >
                <Camera size={22} className="mb-3 text-primary" />
                <p className="font-medium">Live camera scan</p>
                <p className="mt-1 text-sm text-muted-foreground">Capture guided front and side angle frames.</p>
              </button>
            </div>

            {scanMode === 'live' ? (
              <LiveSkinScanCamera
                metadata={liveScanMetadata}
                onComplete={handleLiveScanComplete}
                onCancel={() => setScanMode('upload')}
                onError={(apiError) => setError(formatApiError(apiError))}
              />
            ) : (
            <label className="bg-card border border-card-border border-dashed p-10 rounded-[2rem] flex flex-col items-center justify-center text-center hover-elevate transition-all cursor-pointer relative overflow-hidden group">
              <input
                type="file"
                accept="image/jpeg,image/jpg,image/pjpeg,.jpg,.jpeg,image/png,.png,image/webp,.webp"
                className="sr-only"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) void runAnalysis(file);
                  event.currentTarget.value = '';
                }}
              />
              <div className="absolute inset-0 bg-primary/5 opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none" />
              
              {/* Face Guide SVG */}
              <div className="relative w-48 h-64 mb-8">
                <svg viewBox="0 0 200 260" className="w-full h-full" fill="none" stroke="currentColor">
                  <ellipse cx="100" cy="130" rx="80" ry="110" strokeWidth="2" strokeDasharray="6 6" className="text-primary/40" />
                  <path d="M 60 110 Q 70 100 80 110" strokeWidth="2" strokeLinecap="round" className="text-primary/20" />
                  <path d="M 120 110 Q 130 100 140 110" strokeWidth="2" strokeLinecap="round" className="text-primary/20" />
                  <path d="M 90 160 Q 100 170 110 160" strokeWidth="2" strokeLinecap="round" className="text-primary/20" />
                </svg>
                <div className="absolute inset-0 flex items-center justify-center">
                  <div className="bg-background/80 backdrop-blur p-4 rounded-full shadow-lg">
                    <Camera size={32} className="text-primary" />
                  </div>
                </div>
              </div>

              <h3 className="text-xl font-medium mb-2">Take a photo or upload</h3>
              <p className="text-sm text-muted-foreground mb-8 max-w-sm">
                Ensure good lighting and face forward. Please remove glasses and makeup for accurate results. Screenshots may fail; a real selfie is recommended.
              </p>

              <span className="bg-primary text-primary-foreground px-8 py-3.5 rounded-full font-medium flex items-center gap-2 hover:opacity-90 transition-opacity z-10">
                <Upload size={18} />
                Select Image
              </span>
              {selectedFileName && <p className="text-xs text-muted-foreground mt-4">{selectedFileName}</p>}
            </label>
            )}

            {error && (
              <div className="mt-5 rounded-xl border border-destructive/30 bg-destructive/10 px-4 py-4 text-sm text-destructive">
                <p className="font-medium text-center">{error.message}</p>
                {error.reasonMessages.length > 0 && (
                  <ul className="mt-3 list-disc space-y-1 pl-5 text-left">
                    {error.reasonMessages.map((reason) => (
                      <li key={reason}>{reason}</li>
                    ))}
                  </ul>
                )}
                {error.requestId && (
                  <p className="mt-3 text-center text-xs text-destructive/80">
                    Request ID: {error.requestId}
                  </p>
                )}
                <p className="mt-3 text-center text-xs text-destructive/80">
                  Select another image to retry.
                </p>
              </div>
            )}

            <div className="mt-8 flex justify-center gap-6 text-sm text-muted-foreground">
              <div className="flex items-center gap-1.5"><ShieldCheck size={16} className="text-primary/60" /> Data is secure</div>
              <div className="flex items-center gap-1.5"><ShieldCheck size={16} className="text-primary/60" /> Used only for analysis</div>
            </div>
          </div>
        )}

        {state === 'analyzing' && (
          <ScanStageLoader onComplete={() => undefined} />
        )}

        {state === 'complete' && (
          <div className="animate-in zoom-in duration-500 text-center flex flex-col items-center">
            <div className="w-24 h-24 bg-primary/10 rounded-full flex items-center justify-center mb-6">
              <Sparkles size={48} className="text-primary" />
            </div>
            <h2 className="font-serif text-4xl mb-4">Analysis Complete</h2>
            <p className="text-muted-foreground max-w-sm mb-10">
              GlowUp has finished analyzing your skin profile. Your comprehensive clinical report is ready.
            </p>
            <button 
              onClick={() => setLocation('/scan/report')}
              className="bg-primary text-primary-foreground px-10 py-4 rounded-full font-medium text-lg hover-elevate transition-all"
            >
              View Full Report
            </button>
          </div>
        )}

      </div>
    </AppLayout>
  );
}

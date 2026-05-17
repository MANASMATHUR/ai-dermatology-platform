import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Camera, Check, RefreshCcw, Square, X } from 'lucide-react';
import { analyzeLiveSkinScan, type AnalyzeSkinResponse, type ApiError, type LiveSkinScanFrame } from '@/lib/api';

export const LIVE_SCAN_STEPS = [
  {
    id: 'front',
    label: 'Face forward',
    instruction: 'Look straight at the camera.',
    required: true,
  },
  {
    id: 'left',
    label: 'Turn slightly left',
    instruction: 'Turn your face slightly to the left.',
    required: true,
  },
  {
    id: 'right',
    label: 'Turn slightly right',
    instruction: 'Turn your face slightly to the right.',
    required: true,
  },
  {
    id: 'up',
    label: 'Tilt slightly up',
    instruction: 'Tilt your chin slightly upward.',
    required: false,
  },
  {
    id: 'down',
    label: 'Tilt slightly down',
    instruction: 'Tilt your chin slightly downward.',
    required: false,
  },
] as const;

type LiveStepId = typeof LIVE_SCAN_STEPS[number]['id'];

type CapturedFrame = {
  step: LiveStepId;
  blob: Blob;
  previewUrl: string;
  qualityWarnings: string[];
};

type LiveSkinScanCameraProps = {
  metadata?: object;
  onComplete: (response: AnalyzeSkinResponse) => void;
  onCancel: () => void;
  onError: (error: ApiError) => void;
};

const checklist = ['Good lighting', 'One face only', 'Remove glasses', 'Remove heavy makeup', 'Keep camera steady'];

const qualityWarningText = (warnings: string[]) => {
  if (!warnings.length) return 'Preview looks usable. Backend quality checks still apply.';
  return warnings.join(' ');
};

const getCanvasStats = (canvas: HTMLCanvasElement): string[] => {
  const context = canvas.getContext('2d');
  if (!context) return [];
  const { width, height } = canvas;
  const data = context.getImageData(0, 0, width, height).data;
  let brightness = 0;
  let edge = 0;
  let previous = 0;
  const stride = 16;
  let count = 0;
  for (let index = 0; index < data.length; index += 4 * stride) {
    const value = (data[index] + data[index + 1] + data[index + 2]) / 3;
    brightness += value;
    edge += Math.abs(value - previous);
    previous = value;
    count += 1;
  }
  const avgBrightness = brightness / Math.max(1, count);
  const avgEdge = edge / Math.max(1, count);
  const warnings: string[] = [];
  if (avgBrightness < 55) warnings.push('Image may be too dark.');
  if (avgBrightness > 220) warnings.push('Image may be too bright.');
  if (avgEdge < 3) warnings.push('Image may be blurry.');
  return warnings;
};

export default function LiveSkinScanCamera({ metadata, onComplete, onCancel, onError }: LiveSkinScanCameraProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const capturedRef = useRef<Partial<Record<LiveStepId, CapturedFrame>>>({});
  const [cameraStatus, setCameraStatus] = useState<'idle' | 'starting' | 'ready' | 'unavailable'>('idle');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [captured, setCaptured] = useState<Partial<Record<LiveStepId, CapturedFrame>>>({});
  const [isSubmitting, setIsSubmitting] = useState(false);

  const currentStep = LIVE_SCAN_STEPS[currentIndex];
  const capturedForStep = captured[currentStep.id];
  const requiredCapturedCount = LIVE_SCAN_STEPS.filter((step) => step.required && Boolean(captured[step.id])).length;
  const requiredCaptured = LIVE_SCAN_STEPS.filter((step) => step.required).every((step) => Boolean(captured[step.id]));
  const canFinish = requiredCaptured && !isSubmitting;

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  };

  useEffect(() => {
    capturedRef.current = captured;
  }, [captured]);

  useEffect(() => {
    return () => {
      stopCamera();
      Object.values(capturedRef.current).forEach((frame) => {
        if (frame?.previewUrl) URL.revokeObjectURL(frame.previewUrl);
      });
    };
  }, []);

  const startCamera = async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraStatus('unavailable');
      setCameraError('Live camera scan is not supported in this browser. Upload a photo instead.');
      return;
    }
    setCameraStatus('starting');
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraStatus('ready');
    } catch {
      setCameraStatus('unavailable');
      setCameraError('Camera is unavailable or permission was denied. You can still upload a photo.');
    }
  };

  const captureFrame = async () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext('2d');
    if (!context) return;
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    const qualityWarnings = getCanvasStats(canvas);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.9));
    if (!blob) return;
    setCaptured((previous) => {
      const old = previous[currentStep.id];
      if (old?.previewUrl) URL.revokeObjectURL(old.previewUrl);
      return {
        ...previous,
        [currentStep.id]: {
          step: currentStep.id,
          blob,
          previewUrl: URL.createObjectURL(blob),
          qualityWarnings,
        },
      };
    });
  };

  const retake = () => {
    setCaptured((previous) => {
      const next = { ...previous };
      const old = next[currentStep.id];
      if (old?.previewUrl) URL.revokeObjectURL(old.previewUrl);
      delete next[currentStep.id];
      return next;
    });
  };

  const finishScan = async () => {
    if (!canFinish) return;
    setIsSubmitting(true);
    const frames: LiveSkinScanFrame[] = LIVE_SCAN_STEPS.flatMap((step) => {
      const frame = captured[step.id];
      return frame ? [{ step: step.id, file: frame.blob }] : [];
    });
    const result = await analyzeLiveSkinScan(frames, metadata);
    setIsSubmitting(false);
    if (!result.ok) {
      onError(result);
      return;
    }
    stopCamera();
    onComplete(result.data);
  };

  const progressText = useMemo(() => `${currentIndex + 1} of ${LIVE_SCAN_STEPS.length}`, [currentIndex]);

  return (
    <div className="space-y-5">
      <div className="rounded-3xl border border-card-border bg-card p-4 md:p-6">
        <div className="flex flex-col gap-4 md:flex-row md:items-start md:justify-between">
          <div>
            <p className="text-xs font-medium uppercase tracking-[0.18em] text-muted-foreground">3D-style guided scan</p>
            <h2 className="mt-2 font-serif text-2xl">Live multi-angle scan</h2>
            <p className="mt-1 text-sm text-muted-foreground">
              Capture selected frames only. Video is not streamed continuously to the backend.
            </p>
          </div>
          <button onClick={onCancel} className="inline-flex items-center justify-center gap-2 rounded-xl border border-border px-4 py-2 text-sm font-medium hover:bg-muted">
            <X size={16} /> Cancel
          </button>
        </div>

        <div className="mt-5 grid gap-5 lg:grid-cols-[minmax(0,1fr)_280px]">
          <div className="relative aspect-[4/3] overflow-hidden rounded-2xl bg-black">
            <video ref={videoRef} className="h-full w-full object-cover" playsInline muted />
            {cameraStatus !== 'ready' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-muted text-center">
                <Camera size={42} className="mb-3 text-muted-foreground" />
                <p className="max-w-sm text-sm text-muted-foreground">
                  {cameraError || 'Start your camera to begin the guided scan.'}
                </p>
              </div>
            )}
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div className="h-[70%] w-[54%] rounded-[50%] border-2 border-white/80 shadow-[0_0_0_999px_rgba(0,0,0,0.22)]" />
            </div>
            <div className="absolute left-4 top-4 rounded-full bg-black/55 px-3 py-1 text-xs font-medium text-white">
              {progressText}
            </div>
          </div>

          <aside className="space-y-4">
            <div className="rounded-2xl border border-border p-4">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <p className="text-xs text-muted-foreground">Current angle</p>
                  <h3 className="font-medium">{currentStep.label}</h3>
                </div>
                {capturedForStep && <Check size={18} className="text-emerald-500" />}
              </div>
              <p className="mt-2 text-sm text-muted-foreground">{currentStep.instruction}</p>
              {capturedForStep && (
                <div className="mt-3 overflow-hidden rounded-xl border border-border">
                  <img src={capturedForStep.previewUrl} alt={`${currentStep.label} captured preview`} className="h-28 w-full object-cover" />
                </div>
              )}
              <p className="mt-3 text-xs text-muted-foreground">{capturedForStep ? qualityWarningText(capturedForStep.qualityWarnings) : 'Capture when your face is aligned inside the guide.'}</p>
            </div>

            <div className="rounded-2xl border border-border p-4">
              <p className="mb-3 text-xs font-medium uppercase tracking-[0.16em] text-muted-foreground">Checklist</p>
              <div className="space-y-2">
                {checklist.map((item) => (
                  <div key={item} className="flex items-center gap-2 text-sm text-muted-foreground">
                    <Check size={14} className="text-primary" /> {item}
                  </div>
                ))}
              </div>
            </div>
          </aside>
        </div>

        <div className="mt-5 flex flex-col gap-3 sm:flex-row sm:flex-wrap">
          {cameraStatus !== 'ready' ? (
            <button onClick={startCamera} disabled={cameraStatus === 'starting'} className="inline-flex min-h-12 items-center justify-center gap-2 rounded-xl bg-primary px-5 py-3 font-medium text-primary-foreground disabled:opacity-60">
              <Camera size={18} /> {cameraStatus === 'starting' ? 'Starting camera...' : 'Start camera'}
            </button>
          ) : (
            <>
              <button onClick={captureFrame} className="inline-flex min-h-12 items-center justify-center gap-2 rounded-xl bg-primary px-5 py-3 font-medium text-primary-foreground">
                <Square size={16} /> Capture
              </button>
              <button onClick={retake} disabled={!capturedForStep} className="inline-flex min-h-12 items-center justify-center gap-2 rounded-xl border border-border px-5 py-3 font-medium disabled:opacity-50">
                <RefreshCcw size={16} /> Retake
              </button>
              <button
                onClick={() => setCurrentIndex((index) => Math.min(LIVE_SCAN_STEPS.length - 1, index + 1))}
                disabled={currentIndex >= LIVE_SCAN_STEPS.length - 1}
                className="inline-flex min-h-12 items-center justify-center rounded-xl border border-border px-5 py-3 font-medium disabled:opacity-50"
              >
                Next
              </button>
              <button
                onClick={finishScan}
                disabled={!canFinish}
                className="inline-flex min-h-12 items-center justify-center rounded-xl bg-foreground px-5 py-3 font-medium text-background disabled:opacity-50"
              >
                {isSubmitting ? 'Analyzing frames...' : 'Finish scan'}
              </button>
            </>
          )}
        </div>
        <p className="mt-3 text-xs text-muted-foreground">
          Required frames captured: {requiredCapturedCount}/3. Optional up/down frames improve coverage when available.
        </p>
      </div>
    </div>
  );
}

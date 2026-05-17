import React, { useEffect, useState } from 'react';
import { CheckCircle2, Loader2, Sparkles } from 'lucide-react';

const stages = [
  "Analyzing image quality",
  "Detecting facial landmarks",
  "Segmenting skin regions",
  "Mapping acne & texture",
  "Evaluating pigmentation",
  "Assessing hydration levels",
  "Generating clinical report"
];

export default function ScanStageLoader({ onComplete }: { onComplete: () => void }) {
  const [currentStage, setCurrentStage] = useState(0);

  useEffect(() => {
    if (currentStage >= stages.length) {
      const timer = setTimeout(() => {
        onComplete();
      }, 800);
      return () => clearTimeout(timer);
    }

    const timer = setTimeout(() => {
      setCurrentStage(prev => prev + 1);
    }, 1200 + Math.random() * 800); // 1.2s - 2.0s per stage

    return () => clearTimeout(timer);
  }, [currentStage, onComplete]);

  return (
    <div className="w-full max-w-md mx-auto bg-card border border-card-border rounded-3xl p-8 shadow-2xl relative overflow-hidden">
      <div className="absolute top-0 left-0 w-full h-1 bg-muted">
        <div 
          className="h-full bg-primary transition-all duration-1000 ease-in-out"
          style={{ width: `${(currentStage / stages.length) * 100}%` }}
        />
      </div>

      <div className="flex flex-col items-center text-center mb-8">
        <div className="w-16 h-16 bg-primary/10 rounded-full flex items-center justify-center mb-4 relative">
          <Sparkles className="text-primary animate-pulse" size={28} />
          {currentStage < stages.length && (
            <svg className="absolute inset-0 w-full h-full animate-spin-slow text-primary/30" viewBox="0 0 100 100">
              <circle cx="50" cy="50" r="48" fill="none" stroke="currentColor" strokeWidth="2" strokeDasharray="30 10" />
            </svg>
          )}
        </div>
        <h2 className="font-serif text-2xl">Processing Scan</h2>
        <p className="text-sm text-muted-foreground mt-2">GlowUp AI is analyzing your skin profile</p>
      </div>

      <div className="space-y-4">
        {stages.map((stage, index) => {
          const isCompleted = index < currentStage;
          const isCurrent = index === currentStage;
          const isPending = index > currentStage;

          return (
            <div key={index} className={`flex items-center gap-3 text-sm transition-all duration-500 ${isCompleted ? 'opacity-100' : isCurrent ? 'opacity-100' : 'opacity-30'}`}>
              <div className="w-6 h-6 flex items-center justify-center shrink-0">
                {isCompleted ? (
                  <CheckCircle2 size={20} className="text-primary" />
                ) : isCurrent ? (
                  <Loader2 size={18} className="text-primary animate-spin" />
                ) : (
                  <div className="w-2 h-2 rounded-full bg-muted-foreground/30" />
                )}
              </div>
              <span className={`font-medium ${isCurrent ? 'text-primary' : isCompleted ? 'text-foreground' : 'text-muted-foreground'}`}>
                {stage}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

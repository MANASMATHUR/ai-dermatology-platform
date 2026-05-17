import React from 'react';

interface MetricBarProps {
  label: string;
  value: number;
  status?: string;
  colorClass?: string;
}

export default function MetricBar({ label, value, status, colorClass = "bg-primary" }: MetricBarProps) {
  return (
    <div className="w-full">
      <div className="flex justify-between items-end mb-2">
        <span className="text-sm font-medium">{label}</span>
        <div className="flex items-center gap-2">
          <span className="text-sm font-bold">{value}</span>
          {status && (
            <span className="text-[10px] uppercase tracking-wider px-2 py-0.5 rounded-full bg-muted text-muted-foreground font-medium">
              {status}
            </span>
          )}
        </div>
      </div>
      <div className="h-2 w-full bg-muted rounded-full overflow-hidden">
        <div 
          className={`h-full rounded-full transition-all duration-1000 ease-out ${colorClass}`}
          style={{ width: `${value}%` }}
        />
      </div>
    </div>
  );
}

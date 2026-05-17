import React from 'react';

export default function SkeletonCard() {
  return (
    <div className="bg-card border border-card-border rounded-2xl p-4 flex flex-col gap-4 animate-pulse">
      <div className="w-full aspect-square bg-muted rounded-xl"></div>
      <div className="space-y-2">
        <div className="h-3 w-1/3 bg-muted rounded-full"></div>
        <div className="h-4 w-3/4 bg-muted rounded-full"></div>
      </div>
      <div className="flex gap-2 mt-2">
        <div className="h-5 w-16 bg-muted rounded-full"></div>
        <div className="h-5 w-16 bg-muted rounded-full"></div>
      </div>
      <div className="flex justify-between items-center mt-auto pt-4 border-t border-border">
        <div className="h-4 w-12 bg-muted rounded-full"></div>
        <div className="h-3 w-16 bg-muted rounded-full"></div>
      </div>
    </div>
  );
}

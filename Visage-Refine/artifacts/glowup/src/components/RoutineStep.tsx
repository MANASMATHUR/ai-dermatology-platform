import React from 'react';
import { GripVertical, Clock } from 'lucide-react';
import { Checkbox } from '@/components/ui/checkbox';

interface RoutineStepProps {
  id: string;
  stepNumber: number;
  productName: string;
  instruction: string;
  estimatedMinutes: number;
  completed: boolean;
  onToggle: (id: string) => void;
}

export default function RoutineStep({
  id,
  stepNumber,
  productName,
  instruction,
  estimatedMinutes,
  completed,
  onToggle
}: RoutineStepProps) {
  return (
    <div className={`group flex items-start gap-4 p-4 rounded-2xl transition-all ${completed ? 'bg-muted/50 opacity-75' : 'bg-card border border-card-border hover-elevate'}`}>
      <div className="flex items-center gap-2 mt-1">
        <GripVertical size={16} className="text-muted-foreground opacity-0 group-hover:opacity-100 cursor-grab" />
        <Checkbox 
          checked={completed}
          onCheckedChange={() => onToggle(id)}
          className="h-5 w-5 rounded-full border-primary/50 data-[state=checked]:bg-primary"
        />
      </div>
      
      <div className="flex-1">
        <div className="flex items-center gap-2 mb-1">
          <span className="text-xs font-bold text-primary bg-primary/10 px-2 py-0.5 rounded-full">
            Step {stepNumber}
          </span>
          <div className="flex items-center gap-1 text-xs text-muted-foreground ml-auto">
            <Clock size={12} />
            {estimatedMinutes} min
          </div>
        </div>
        <h4 className={`font-medium text-sm ${completed ? 'line-through text-muted-foreground' : ''}`}>
          {productName}
        </h4>
        <p className="text-sm text-muted-foreground mt-1 leading-relaxed">
          {instruction}
        </p>
      </div>
    </div>
  );
}

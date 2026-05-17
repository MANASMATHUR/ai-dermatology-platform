import React from 'react';
import { CheckCircle2, AlertTriangle, XCircle, Info } from 'lucide-react';

interface IngredientTagProps {
  name: string;
  status: 'safe' | 'caution' | 'avoid' | 'beneficial';
}

export default function IngredientTag({ name, status }: IngredientTagProps) {
  const configs = {
    safe: {
      color: 'bg-green-100 text-green-800 border-green-200 dark:bg-green-900/30 dark:text-green-300 dark:border-green-800',
      icon: CheckCircle2
    },
    beneficial: {
      color: 'bg-blue-100 text-blue-800 border-blue-200 dark:bg-blue-900/30 dark:text-blue-300 dark:border-blue-800',
      icon: Info
    },
    caution: {
      color: 'bg-yellow-100 text-yellow-800 border-yellow-200 dark:bg-yellow-900/30 dark:text-yellow-300 dark:border-yellow-800',
      icon: AlertTriangle
    },
    avoid: {
      color: 'bg-red-100 text-red-800 border-red-200 dark:bg-red-900/30 dark:text-red-300 dark:border-red-800',
      icon: XCircle
    }
  };

  const config = configs[status];
  const Icon = config.icon;

  return (
    <div className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium border ${config.color}`}>
      <Icon size={12} />
      {name}
    </div>
  );
}

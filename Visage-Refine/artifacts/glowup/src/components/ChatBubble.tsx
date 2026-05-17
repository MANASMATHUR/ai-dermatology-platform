import React from 'react';
import { Sparkles } from 'lucide-react';

interface ChatBubbleProps {
  role: 'user' | 'ai';
  content: string;
  timestamp?: string;
  children?: React.ReactNode;
}

export default function ChatBubble({ role, content, timestamp, children }: ChatBubbleProps) {
  const isAi = role === 'ai';

  return (
    <div className={`flex w-full ${isAi ? 'justify-start' : 'justify-end'} mb-4`}>
      <div className={`flex max-w-[85%] md:max-w-[75%] ${isAi ? 'flex-row' : 'flex-row-reverse'} items-end gap-2`}>
        {isAi && (
          <div className="w-8 h-8 rounded-full bg-primary/20 flex items-center justify-center shrink-0 mb-1">
            <Sparkles size={14} className="text-primary" />
          </div>
        )}
        
        <div className="flex flex-col gap-1">
          <div 
            className={`px-4 py-3 text-sm leading-relaxed ${
              isAi 
                ? 'bg-card border border-card-border text-card-foreground rounded-2xl rounded-bl-sm shadow-sm' 
                : 'bg-primary text-primary-foreground rounded-2xl rounded-br-sm shadow-md'
            }`}
          >
            {content}
            {children && (
              <div className="mt-3 pt-3 border-t border-border/50">
                {children}
              </div>
            )}
          </div>
          {timestamp && (
            <span className={`text-[10px] text-muted-foreground ${isAi ? 'ml-1' : 'mr-1 text-right'}`}>
              {timestamp}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

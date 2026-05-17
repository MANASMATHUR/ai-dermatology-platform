import React from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import RoutineStep from '@/components/RoutineStep';
import ScoreRing from '@/components/ScoreRing';
import { useAppContext } from '@/contexts/AppContext';
import { Sun, Moon, Plus, Clock, Trash2 } from 'lucide-react';
import { useToast } from '@/hooks/use-toast';
import { getStoredItem, setStoredItem } from '@/lib/store';

export default function RoutinePage() {
  const { routine, toggleRoutineStep } = useAppContext();
  const { toast } = useToast();
  const [intelligenceItems, setIntelligenceItems] = React.useState<any[]>(() => getStoredItem('glowup_routine_items_fallback', []));
  
  const morningRoutine = routine.filter(r => r.timeOfDay === 'Morning').sort((a,b) => a.stepNumber - b.stepNumber);
  const eveningRoutine = routine.filter(r => r.timeOfDay === 'Evening').sort((a,b) => a.stepNumber - b.stepNumber);
  
  const totalSteps = routine.length;
  const completedSteps = routine.filter(r => r.completed).length;
  const completionScore = totalSteps > 0 ? Math.round((completedSteps / totalSteps) * 100) : 0;

  const handleAddStep = () => {
    toast({
      title: "Coming Soon",
      description: "Custom step addition will be available in the next update.",
    });
  };

  const removeIntelligenceItem = (id: string) => {
    const next = intelligenceItems.filter(item => item.id !== id);
    setIntelligenceItems(next);
    setStoredItem('glowup_routine_items_fallback', next);
    toast({ title: 'Removed from routine' });
  };

  return (
    <AppLayout>
      <SEO title="My Routine" noIndex={true} />
      <div className="p-6 md:p-10 max-w-5xl mx-auto">
        <header className="flex flex-col md:flex-row justify-between items-start md:items-end gap-6 mb-10">
          <div>
            <h1 className="font-serif text-3xl md:text-4xl mb-2">My Routine</h1>
            <p className="text-muted-foreground">Your personalized clinical ritual.</p>
          </div>
          <div className="bg-card border border-card-border px-6 py-4 rounded-2xl flex items-center gap-6">
            <div>
              <p className="text-sm font-medium mb-1">Today's Progress</p>
              <p className="text-2xl font-serif">{completedSteps}<span className="text-muted-foreground text-lg">/{totalSteps}</span></p>
            </div>
            <ScoreRing score={completionScore} size={60} strokeWidth={6} />
          </div>
        </header>

        <div className="grid md:grid-cols-2 gap-8 md:gap-12">
          {/* Morning */}
          <div>
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-full bg-amber-100 text-amber-600 flex items-center justify-center">
                  <Sun size={20} />
                </div>
                <h2 className="font-serif text-2xl">Morning</h2>
              </div>
              <button onClick={handleAddStep} className="text-primary hover:bg-primary/10 p-2 rounded-full transition-colors">
                <Plus size={20} />
              </button>
            </div>
            
            <div className="space-y-4">
              {morningRoutine.length > 0 ? (
                morningRoutine.map(step => (
                  <RoutineStep key={step.id} {...step} onToggle={toggleRoutineStep} />
                ))
              ) : (
                <div className="text-center p-8 bg-muted/50 rounded-2xl border border-dashed border-border">
                  <p className="text-muted-foreground text-sm">No morning steps configured.</p>
                </div>
              )}
            </div>
          </div>

          {/* Evening */}
          <div>
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-full bg-indigo-100 text-indigo-600 flex items-center justify-center">
                  <Moon size={20} />
                </div>
                <h2 className="font-serif text-2xl">Evening</h2>
              </div>
              <button onClick={handleAddStep} className="text-primary hover:bg-primary/10 p-2 rounded-full transition-colors">
                <Plus size={20} />
              </button>
            </div>
            
            <div className="space-y-4">
              {eveningRoutine.length > 0 ? (
                eveningRoutine.map(step => (
                  <RoutineStep key={step.id} {...step} onToggle={toggleRoutineStep} />
                ))
              ) : (
                <div className="text-center p-8 bg-muted/50 rounded-2xl border border-dashed border-border">
                  <p className="text-muted-foreground text-sm">No evening steps configured.</p>
                </div>
              )}
            </div>
          </div>
        </div>

        {intelligenceItems.length > 0 && (
          <section className="mt-10">
            <h2 className="font-serif text-2xl mb-4">Product Intelligence additions</h2>
            <div className="grid gap-3 md:grid-cols-2">
              {intelligenceItems.map(item => (
                <div key={item.id} className="rounded-2xl border border-card-border bg-card p-4">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="text-xs uppercase tracking-wide text-muted-foreground">{item.step_type || 'other'} · {item.routine_slot || 'as needed'}</p>
                      <h3 className="mt-1 font-medium">{item.product?.name || item.product?.product_name || 'Product name unavailable'}</h3>
                    </div>
                    <button type="button" onClick={() => removeIntelligenceItem(item.id)} className="text-muted-foreground hover:text-red-500">
                      <Trash2 size={15} />
                    </button>
                  </div>
                  <div className="mt-3 flex flex-wrap gap-2 text-xs text-muted-foreground">
                    {(item.frequency?.times || []).map((time: string) => (
                      <span key={time} className="inline-flex items-center gap-1 rounded-md bg-muted px-2 py-1"><Clock size={12} /> {time}</span>
                    ))}
                    <span className="rounded-md bg-muted px-2 py-1">Reminder: stored locally</span>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </AppLayout>
  );
}

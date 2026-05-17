import React, { useState } from 'react';
import SEO from '@/components/SEO';
import { Link, useLocation } from 'wouter';
import { ArrowLeft, CheckCircle2 } from 'lucide-react';
import { useAppContext } from '@/contexts/AppContext';

const STEPS = 7;

const SKIN_TYPES = [
  { id: 'Normal', desc: 'Balanced, neither too oily nor too dry' },
  { id: 'Dry', desc: 'Flaky, rough, or tight feeling' },
  { id: 'Oily', desc: 'Shiny, prone to breakouts' },
  { id: 'Combination', desc: 'Oily T-zone, dry cheeks' },
  { id: 'Sensitive', desc: 'Prone to redness, stinging, or irritation' }
];

const CONCERNS = ['Acne', 'Dark spots', 'Fine lines', 'Uneven tone', 'Dryness', 'Sensitivity', 'Redness', 'Pores', 'Hyperpigmentation'];
const INGREDIENTS = ['Fragrance', 'Alcohol', 'Parabens', 'Sulfates', 'Retinol', 'Niacinamide', 'Acids'];

export default function OnboardingPage() {
  const [, setLocation] = useLocation();
  const { profile, updateProfile } = useAppContext();
  const [step, setStep] = useState(1);

  const nextStep = () => {
    if (step < STEPS) setStep(step + 1);
    else finishOnboarding();
  };

  const finishOnboarding = () => {
    updateProfile({ isComplete: true });
    setLocation('/dashboard');
  };

  return (
    <div className="min-h-[100dvh] bg-background flex flex-col items-center justify-center p-6 pb-24 relative overflow-hidden">
      <SEO title="Create Your Skin Profile" noIndex={true} />
      {/* Progress Bar */}
      <div className="absolute top-0 left-0 w-full h-1 bg-muted">
        <div className="h-full bg-primary transition-all duration-300 ease-out" style={{ width: `${(step / STEPS) * 100}%` }} />
      </div>

      <div className="w-full max-w-2xl bg-card border border-card-border p-8 md:p-12 rounded-[2rem] shadow-xl relative z-10 min-h-[450px] flex flex-col">
        {step > 1 && step < STEPS && (
          <button onClick={() => setStep(step - 1)} className="absolute top-8 left-8 text-muted-foreground hover:text-foreground">
            <ArrowLeft size={24} />
          </button>
        )}

        <div className="flex-1 flex flex-col justify-center mt-8">
          {step === 1 && (
            <div className="animate-in fade-in slide-in-from-bottom-4 duration-500 text-center">
              <h2 className="font-serif text-3xl mb-6">Let's get to know you</h2>
              <div className="space-y-4 max-w-sm mx-auto text-left">
                <div>
                  <label className="text-sm font-medium mb-1.5 block">What should we call you?</label>
                  <input 
                    type="text" 
                    value={profile.name} 
                    onChange={e => updateProfile({ name: e.target.value })}
                    className="w-full px-4 py-3 rounded-xl border border-input bg-card"
                    placeholder="Your name"
                  />
                </div>
                <div>
                  <label className="text-sm font-medium mb-1.5 block">Age (Optional)</label>
                  <input 
                    type="number" 
                    value={profile.age} 
                    onChange={e => updateProfile({ age: e.target.value })}
                    className="w-full px-4 py-3 rounded-xl border border-input bg-card"
                    placeholder="e.g. 28"
                  />
                </div>
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="animate-in fade-in slide-in-from-bottom-4 duration-500">
              <h2 className="font-serif text-3xl mb-8 text-center">What is your skin type?</h2>
              <div className="grid gap-3 max-w-md mx-auto">
                {SKIN_TYPES.map(type => (
                  <button
                    key={type.id}
                    onClick={() => updateProfile({ skinType: type.id })}
                    className={`p-4 rounded-xl border text-left transition-all flex items-center justify-between ${profile.skinType === type.id ? 'border-primary bg-primary/5 ring-1 ring-primary' : 'border-border hover:border-primary/50'}`}
                  >
                    <div>
                      <div className="font-medium">{type.id}</div>
                      <div className="text-sm text-muted-foreground mt-0.5">{type.desc}</div>
                    </div>
                    {profile.skinType === type.id && <CheckCircle2 className="text-primary" />}
                  </button>
                ))}
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="animate-in fade-in slide-in-from-bottom-4 duration-500">
              <h2 className="font-serif text-3xl mb-8 text-center">What are your main concerns?</h2>
              <div className="flex flex-wrap gap-3 justify-center max-w-lg mx-auto">
                {CONCERNS.map(concern => {
                  const isSelected = profile.concerns.includes(concern);
                  return (
                    <button
                      key={concern}
                      onClick={() => {
                        if (isSelected) {
                          updateProfile({ concerns: profile.concerns.filter(c => c !== concern) });
                        } else {
                          updateProfile({ concerns: [...profile.concerns, concern] });
                        }
                      }}
                      className={`px-5 py-2.5 rounded-full text-sm font-medium border transition-all ${isSelected ? 'bg-primary text-primary-foreground border-primary' : 'bg-card border-border hover:border-primary/50'}`}
                    >
                      {concern}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {step === 4 && (
            <div className="animate-in fade-in slide-in-from-bottom-4 duration-500 text-center">
              <h2 className="font-serif text-3xl mb-2">Climate matters</h2>
              <p className="text-muted-foreground mb-8">Where you live affects your skin's hydration.</p>
              <div className="max-w-sm mx-auto text-left">
                <input 
                  type="text" 
                  value={profile.climate} 
                  onChange={e => updateProfile({ climate: e.target.value })}
                  className="w-full px-4 py-3 rounded-xl border border-input bg-card mb-4"
                  placeholder="e.g. San Francisco, CA"
                />
              </div>
            </div>
          )}

          {step === 5 && (
            <div className="animate-in fade-in slide-in-from-bottom-4 duration-500 text-center">
              <h2 className="font-serif text-3xl mb-8">What's your preferred budget?</h2>
              <div className="grid grid-cols-2 gap-4 max-w-md mx-auto">
                {['Budget-friendly', 'Mid-range', 'Premium', 'Luxury'].map(budget => (
                  <button
                    key={budget}
                    onClick={() => updateProfile({ budget })}
                    className={`p-4 rounded-xl border text-center font-medium transition-all ${profile.budget === budget ? 'border-primary bg-primary/5 ring-1 ring-primary' : 'border-border hover:border-primary/50'}`}
                  >
                    {budget}
                  </button>
                ))}
              </div>
            </div>
          )}

          {step === 6 && (
            <div className="animate-in fade-in slide-in-from-bottom-4 duration-500 text-center">
              <h2 className="font-serif text-3xl mb-2">Any ingredients to avoid?</h2>
              <p className="text-muted-foreground mb-8">Select anything you're sensitive to.</p>
              <div className="flex flex-wrap gap-3 justify-center max-w-lg mx-auto">
                {INGREDIENTS.map(ing => {
                  const isSelected = profile.avoidIngredients.includes(ing);
                  return (
                    <button
                      key={ing}
                      onClick={() => {
                        if (isSelected) {
                          updateProfile({ avoidIngredients: profile.avoidIngredients.filter(i => i !== ing) });
                        } else {
                          updateProfile({ avoidIngredients: [...profile.avoidIngredients, ing] });
                        }
                      }}
                      className={`px-5 py-2.5 rounded-full text-sm font-medium border transition-all ${isSelected ? 'bg-destructive text-destructive-foreground border-destructive' : 'bg-card border-border hover:border-destructive/50'}`}
                    >
                      {ing}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {step === 7 && (
            <div className="animate-in zoom-in duration-700 text-center flex flex-col items-center">
              <div className="w-24 h-24 bg-green-100 rounded-full flex items-center justify-center mb-6">
                <CheckCircle2 size={48} className="text-green-600" />
              </div>
              <h2 className="font-serif text-4xl mb-2">Your profile is ready</h2>
              <p className="text-muted-foreground max-w-sm mb-8">
                We've customized GlowUp for your {profile.skinType.toLowerCase()} skin and concerns.
              </p>
            </div>
          )}
        </div>

        <div className="mt-12 flex justify-center">
          <button 
            onClick={nextStep}
            disabled={
              (step === 1 && !profile.name) || 
              (step === 2 && !profile.skinType) || 
              (step === 5 && !profile.budget)
            }
            className="bg-primary text-primary-foreground px-12 py-3.5 rounded-full font-medium min-w-[200px] hover:opacity-90 transition-opacity disabled:opacity-50"
          >
            {step === STEPS ? 'Go to Dashboard' : 'Continue'}
          </button>
        </div>
      </div>
    </div>
  );
}

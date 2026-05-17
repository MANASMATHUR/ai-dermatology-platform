import React, { useState } from 'react';
import SEO from '@/components/SEO';
import { Link, useLocation } from 'wouter';
import { useForm } from 'react-hook-form';
import { z } from 'zod';
import { zodResolver } from '@hookform/resolvers/zod';
import { ArrowRight, Eye, EyeOff } from 'lucide-react';
import { useAppContext } from '@/contexts/AppContext';
import { signInWithGoogle, signUpWithEmail, type AuthResult } from '@/lib/auth';

const signupSchema = z.object({
  name: z.string().min(2, "Name is required"),
  email: z.string().email("Invalid email address"),
  password: z.string().min(8, "Password must be at least 8 characters"),
  agreeTerms: z.boolean().refine(val => val, "You must agree to the terms"),
});

type SignupForm = z.infer<typeof signupSchema>;

export default function SignupPage() {
  const [, setLocation] = useLocation();
  const { setUser, updateProfile } = useAppContext();
  const [showPassword, setShowPassword] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [isAuthLoading, setIsAuthLoading] = useState(false);

  const form = useForm<SignupForm>({
    resolver: zodResolver(signupSchema),
    defaultValues: {
      name: '',
      email: '',
      password: '',
      agreeTerms: false,
    }
  });

  const passwordValue = form.watch('password');
  
  const getPasswordStrength = (pass: string) => {
    if (!pass) return 0;
    let strength = 0;
    if (pass.length >= 8) strength += 1;
    if (/[A-Z]/.test(pass)) strength += 1;
    if (/[0-9]/.test(pass)) strength += 1;
    if (/[^A-Za-z0-9]/.test(pass)) strength += 1;
    return strength;
  };

  const strength = getPasswordStrength(passwordValue);

  const completeSignup = (result: AuthResult, fallbackName = '') => {
    const name = result.user.displayName || fallbackName;
    setUser({
      uid: result.user.uid,
      name,
      email: result.user.email || '',
      photoURL: result.user.photoURL || '',
    });
    if (name) updateProfile({ name });
    setLocation('/onboarding');
  };

  const onSubmit = async (data: SignupForm) => {
    setAuthError(null);
    setIsAuthLoading(true);
    try {
      completeSignup(await signUpWithEmail({ name: data.name, email: data.email, password: data.password }), data.name);
    } catch (error) {
      setAuthError(error instanceof Error ? error.message : 'Unable to create account.');
    } finally {
      setIsAuthLoading(false);
    }
  };

  const handleGoogleAuth = async () => {
    setAuthError(null);
    setIsAuthLoading(true);
    try {
      completeSignup(await signInWithGoogle());
    } catch (error) {
      setAuthError(error instanceof Error ? error.message : 'Unable to continue with Google.');
    } finally {
      setIsAuthLoading(false);
    }
  };

  return (
    <div className="min-h-[100dvh] flex flex-col md:flex-row bg-background">
      <SEO title="Create Account" noIndex={true} />
      <div className="hidden md:flex flex-1 bg-muted relative items-center justify-center p-12 overflow-hidden">
        <img 
          src="https://images.unsplash.com/photo-1570172619644-dfd03ed5d881?auto=format&fit=crop&q=80&w=1200" 
          alt="Editorial skincare" 
          className="absolute inset-0 w-full h-full object-cover mix-blend-multiply opacity-40"
        />
        <div className="relative z-10 max-w-md text-center">
          <Link href="/" className="font-serif text-3xl tracking-tight text-primary mb-12 block">GlowUp</Link>
          <h2 className="font-serif text-4xl leading-tight mb-4">Your journey to healthier skin begins here.</h2>
        </div>
      </div>

      <div className="flex-1 flex flex-col justify-center px-6 py-12 md:px-16 lg:px-24">
        <div className="w-full max-w-md mx-auto">
          <Link href="/" className="md:hidden font-serif text-2xl tracking-tight text-primary mb-8 block text-center">GlowUp</Link>
          
          <h1 className="text-3xl font-serif mb-2">Create an account</h1>
          <p className="text-muted-foreground mb-8">Join GlowUp to start your personalized skincare journey.</p>

          <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-5">
            {authError && (
              <div className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-800">
                {authError}
              </div>
            )}
            <div className="space-y-1.5">
              <label className="text-sm font-medium">Full Name</label>
              <input 
                {...form.register("name")}
                type="text" 
                placeholder="Jane Doe"
                disabled={isAuthLoading}
                className="w-full px-4 py-3 rounded-xl border border-input bg-card focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition-all"
              />
              {form.formState.errors.name && (
                <p className="text-xs text-destructive">{form.formState.errors.name.message}</p>
              )}
            </div>

            <div className="space-y-1.5">
              <label className="text-sm font-medium">Email</label>
              <input 
                {...form.register("email")}
                type="email" 
                placeholder="hello@example.com"
                disabled={isAuthLoading}
                className="w-full px-4 py-3 rounded-xl border border-input bg-card focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition-all"
              />
              {form.formState.errors.email && (
                <p className="text-xs text-destructive">{form.formState.errors.email.message}</p>
              )}
            </div>

            <div className="space-y-1.5">
              <label className="text-sm font-medium">Password</label>
              <div className="relative">
                <input 
                  {...form.register("password")}
                  type={showPassword ? "text" : "password"} 
                  disabled={isAuthLoading}
                  className="w-full px-4 py-3 rounded-xl border border-input bg-card focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition-all"
                />
                <button 
                  type="button"
                  onClick={() => setShowPassword(!showPassword)}
                  className="absolute right-4 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                >
                  {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
              
              {/* Password Strength Indicator */}
              <div className="flex gap-1 pt-1">
                {[1, 2, 3, 4].map((level) => (
                  <div 
                    key={level} 
                    className={`h-1 flex-1 rounded-full transition-colors ${
                      strength >= level 
                        ? strength < 2 ? 'bg-red-400' : strength < 3 ? 'bg-yellow-400' : 'bg-green-500'
                        : 'bg-muted'
                    }`}
                  />
                ))}
              </div>

              {form.formState.errors.password && (
                <p className="text-xs text-destructive">{form.formState.errors.password.message}</p>
              )}
            </div>

            <div className="flex items-start gap-3 pt-2">
              <input 
                {...form.register("agreeTerms")}
                type="checkbox"
                id="terms"
                disabled={isAuthLoading}
                className="mt-1 w-4 h-4 rounded border-input text-primary focus:ring-primary"
              />
              <label htmlFor="terms" className="text-sm text-muted-foreground leading-snug">
                I agree to the Terms of Service and Privacy Policy.
              </label>
            </div>
            {form.formState.errors.agreeTerms && (
              <p className="text-xs text-destructive">{form.formState.errors.agreeTerms.message}</p>
            )}

            <button 
              type="submit" 
              disabled={isAuthLoading}
              className="w-full bg-primary text-primary-foreground py-3.5 rounded-xl font-medium flex items-center justify-center gap-2 hover:opacity-90 transition-opacity mt-6"
            >
              {isAuthLoading ? 'Creating account...' : 'Continue'} <ArrowRight size={18} />
            </button>
          </form>

          <button
            type="button"
            onClick={() => void handleGoogleAuth()}
            disabled={isAuthLoading}
            className="mt-4 w-full border border-border bg-card py-3.5 rounded-xl font-medium hover:bg-muted transition-colors disabled:opacity-60"
          >
            {isAuthLoading ? 'Please wait...' : 'Continue with Google'}
          </button>

          <div className="mt-8 text-center text-sm text-muted-foreground">
            Already have an account? <Link href="/login" className="text-primary font-medium hover:underline">Log in</Link>
          </div>
        </div>
      </div>
    </div>
  );
}

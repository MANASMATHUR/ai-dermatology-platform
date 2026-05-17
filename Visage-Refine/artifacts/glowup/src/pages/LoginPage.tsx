import React from 'react';
import SEO from '@/components/SEO';
import { Link, useLocation } from 'wouter';
import { useForm } from 'react-hook-form';
import { z } from 'zod';
import { zodResolver } from '@hookform/resolvers/zod';
import { ArrowRight, Eye, EyeOff } from 'lucide-react';
import { useAppContext } from '@/contexts/AppContext';
import { signInWithEmail, signInWithGoogle, type AuthResult } from '@/lib/auth';

const loginSchema = z.object({
  email: z.string().email("Invalid email address"),
  password: z.string().min(1, "Password is required"),
});

type LoginForm = z.infer<typeof loginSchema>;

export default function LoginPage() {
  const [, setLocation] = useLocation();
  const { setUser } = useAppContext();
  const [showPassword, setShowPassword] = React.useState(false);
  const [authError, setAuthError] = React.useState<string | null>(null);
  const [isAuthLoading, setIsAuthLoading] = React.useState(false);

  const form = useForm<LoginForm>({
    resolver: zodResolver(loginSchema),
    defaultValues: {
      email: '',
      password: '',
    }
  });

  const completeLogin = (result: AuthResult) => {
    setUser({
      uid: result.user.uid,
      name: result.user.displayName || '',
      email: result.user.email || '',
      photoURL: result.user.photoURL || '',
    });
    setLocation('/dashboard');
  };

  const onSubmit = async (data: LoginForm) => {
    setAuthError(null);
    setIsAuthLoading(true);
    try {
      completeLogin(await signInWithEmail({ email: data.email, password: data.password }));
    } catch (error) {
      setAuthError(error instanceof Error ? error.message : 'Unable to sign in.');
    } finally {
      setIsAuthLoading(false);
    }
  };

  const handleGoogleAuth = async () => {
    setAuthError(null);
    setIsAuthLoading(true);
    try {
      completeLogin(await signInWithGoogle());
    } catch (error) {
      setAuthError(error instanceof Error ? error.message : 'Unable to sign in with Google.');
    } finally {
      setIsAuthLoading(false);
    }
  };

  return (
    <div className="min-h-[100dvh] flex flex-col md:flex-row bg-background">
      <SEO title="Sign In" noIndex={true} />
      <div className="hidden md:flex flex-1 bg-muted relative items-center justify-center p-12 overflow-hidden">
        <img 
          src="https://images.unsplash.com/photo-1615397323381-8b049b4c023f?auto=format&fit=crop&q=80&w=1200" 
          alt="Editorial skincare" 
          className="absolute inset-0 w-full h-full object-cover mix-blend-multiply opacity-50"
        />
        <div className="relative z-10 max-w-md text-center">
          <Link href="/" className="font-serif text-3xl tracking-tight text-primary mb-12 block">GlowUp</Link>
          <h2 className="font-serif text-4xl leading-tight mb-4">Science meets ritual.</h2>
          <p className="text-lg text-muted-foreground">Log in to track your progress and access your personalized routine.</p>
        </div>
      </div>

      <div className="flex-1 flex flex-col justify-center px-6 py-12 md:px-16 lg:px-24">
        <div className="w-full max-w-md mx-auto">
          <Link href="/" className="md:hidden font-serif text-2xl tracking-tight text-primary mb-12 block text-center">GlowUp</Link>
          
          <h1 className="text-3xl font-serif mb-2">Welcome back</h1>
          <p className="text-muted-foreground mb-8">Enter your details to access your account.</p>

          <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-5">
            {authError && (
              <div className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-800">
                {authError}
              </div>
            )}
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
              <div className="flex justify-between items-center">
                <label className="text-sm font-medium">Password</label>
                <Link href="/forgot-password" className="text-xs text-primary hover:underline">Forgot password?</Link>
              </div>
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
              {form.formState.errors.password && (
                <p className="text-xs text-destructive">{form.formState.errors.password.message}</p>
              )}
            </div>

            <button 
              type="submit" 
              disabled={isAuthLoading}
              className="w-full bg-primary text-primary-foreground py-3.5 rounded-xl font-medium flex items-center justify-center gap-2 hover:opacity-90 transition-opacity mt-4"
            >
              {isAuthLoading ? 'Signing in...' : 'Sign In'} <ArrowRight size={18} />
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
            Don't have an account? <Link href="/signup" className="text-primary font-medium hover:underline">Sign up</Link>
          </div>
        </div>
      </div>
    </div>
  );
}

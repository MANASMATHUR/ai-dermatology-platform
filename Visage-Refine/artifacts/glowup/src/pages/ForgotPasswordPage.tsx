import React from 'react';
import SEO from '@/components/SEO';
import { Link } from 'wouter';
import { useForm } from 'react-hook-form';
import { z } from 'zod';
import { zodResolver } from '@hookform/resolvers/zod';
import { ArrowRight, ArrowLeft } from 'lucide-react';
import { useToast } from '@/hooks/use-toast';

const forgotPasswordSchema = z.object({
  email: z.string().email("Invalid email address"),
});

type ForgotPasswordForm = z.infer<typeof forgotPasswordSchema>;

export default function ForgotPasswordPage() {
  const { toast } = useToast();
  const [submitted, setSubmitted] = React.useState(false);

  const form = useForm<ForgotPasswordForm>({
    resolver: zodResolver(forgotPasswordSchema),
    defaultValues: { email: '' }
  });

  const onSubmit = (data: ForgotPasswordForm) => {
    toast({ title: "Reset link sent", description: "If an account exists, a reset link has been sent to your email." });
    setSubmitted(true);
  };

  return (
    <div className="min-h-[100dvh] flex items-center justify-center bg-background p-6">
      <SEO title="Reset Password" noIndex={true} />
      <div className="w-full max-w-md bg-card border border-card-border p-8 rounded-3xl shadow-lg">
        <Link href="/login" className="inline-flex items-center gap-2 text-sm text-muted-foreground hover:text-foreground mb-8 transition-colors">
          <ArrowLeft size={16} /> Back to login
        </Link>

        {submitted ? (
          <div className="text-center animate-in fade-in zoom-in duration-500">
            <div className="w-16 h-16 bg-primary/10 rounded-full flex items-center justify-center mx-auto mb-6">
              <div className="w-8 h-8 bg-primary rounded-full" />
            </div>
            <h2 className="font-serif text-3xl mb-2">Check your email</h2>
            <p className="text-muted-foreground mb-8">
              We've sent password reset instructions to your email address.
            </p>
            <Link href="/login" className="block w-full bg-primary text-primary-foreground py-3.5 rounded-xl font-medium hover:opacity-90 transition-opacity">
              Return to login
            </Link>
          </div>
        ) : (
          <div className="animate-in fade-in slide-in-from-bottom-4 duration-500">
            <h1 className="text-3xl font-serif mb-2">Reset password</h1>
            <p className="text-muted-foreground mb-8">Enter your email and we'll send you a reset link.</p>

            <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-5">
              <div className="space-y-1.5">
                <label className="text-sm font-medium">Email</label>
                <input 
                  {...form.register("email")}
                  type="email" 
                  placeholder="hello@example.com"
                  className="w-full px-4 py-3 rounded-xl border border-input bg-card focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition-all"
                />
                {form.formState.errors.email && (
                  <p className="text-xs text-destructive">{form.formState.errors.email.message}</p>
                )}
              </div>

              <button 
                type="submit" 
                className="w-full bg-primary text-primary-foreground py-3.5 rounded-xl font-medium flex items-center justify-center gap-2 hover:opacity-90 transition-opacity mt-4"
              >
                Send reset link <ArrowRight size={18} />
              </button>
            </form>
          </div>
        )}
      </div>
    </div>
  );
}

import React from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import ScoreRing from '@/components/ScoreRing';
import RoutineStep from '@/components/RoutineStep';
import MetricBar from '@/components/MetricBar';
import ProductCard from '@/components/ProductCard';
import PostCard from '@/components/PostCard';
import { useAppContext } from '@/contexts/AppContext';
import { Camera, Search, Sparkles, ArrowRight } from 'lucide-react';
import { Link } from 'wouter';
import { mockProducts, mockPosts } from '@/lib/mockData';
import { LineChart, Line, ResponsiveContainer, YAxis } from 'recharts';

const mockChartData = [
  { day: '1', score: 75 },
  { day: '2', score: 78 },
  { day: '3', score: 76 },
  { day: '4', score: 82 },
  { day: '5', score: 85 },
  { day: '6', score: 84 },
  { day: '7', score: 87 },
];

export default function DashboardPage() {
  const { profile, routine, toggleRoutineStep } = useAppContext();
  const morningRoutine = routine.filter(r => r.timeOfDay === 'Morning');
  const completedMorning = morningRoutine.filter(r => r.completed).length;
  const morningProgress = morningRoutine.length > 0 ? (completedMorning / morningRoutine.length) * 100 : 0;

  return (
    <AppLayout>
      <SEO title="Dashboard" noIndex={true} />
      <div className="p-6 md:p-10 max-w-7xl mx-auto space-y-8">
        <header className="mb-8">
          <h1 className="font-serif text-3xl md:text-4xl mb-2">Good morning, {profile.name || 'Beautiful'}</h1>
          <p className="text-muted-foreground">Here's your skin summary for today.</p>
        </header>

        {/* Top Section */}
        <div className="grid lg:grid-cols-3 gap-6">
          <div className="lg:col-span-1 bg-card border border-card-border p-6 rounded-3xl flex flex-col items-center justify-center text-center relative overflow-hidden hover-elevate">
            <h3 className="font-medium mb-6 w-full text-left">Today's Skin Score</h3>
            <ScoreRing score={87} size={160} strokeWidth={10} color="var(--color-primary)" />
            <p className="text-sm text-muted-foreground mt-6 mb-2">Last analyzed: 3 days ago</p>
            <div className="h-12 w-full mt-2 opacity-50">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={mockChartData}>
                  <YAxis domain={['dataMin - 5', 'dataMax + 5']} hide />
                  <Line type="monotone" dataKey="score" stroke="currentColor" className="text-primary" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="lg:col-span-1 bg-card border border-card-border p-6 rounded-3xl hover-elevate">
            <div className="flex justify-between items-center mb-6">
              <h3 className="font-medium">Morning Routine</h3>
              <span className="text-sm text-muted-foreground">{completedMorning}/{morningRoutine.length} done</span>
            </div>
            
            <div className="w-full bg-muted h-2 rounded-full mb-6 overflow-hidden">
              <div className="bg-primary h-full transition-all duration-500" style={{ width: `${morningProgress}%` }} />
            </div>

            <div className="space-y-3">
              {morningRoutine.slice(0, 3).map(step => (
                <RoutineStep 
                  key={step.id} 
                  {...step} 
                  onToggle={toggleRoutineStep}
                />
              ))}
            </div>
          </div>

          <div className="lg:col-span-1 flex flex-col gap-4">
            <Link href="/scan" className="bg-primary text-primary-foreground p-6 rounded-3xl flex-1 flex flex-col justify-center hover:opacity-90 transition-opacity">
              <Camera size={28} className="mb-4" />
              <h3 className="font-serif text-2xl mb-1">New Scan</h3>
              <p className="opacity-80 text-sm">Analyze your skin today</p>
            </Link>
            
            <div className="flex gap-4 flex-1">
              <Link href="/products/analyze" className="bg-card border border-card-border p-5 rounded-3xl flex-1 flex flex-col justify-center hover-elevate">
                <Search size={24} className="mb-3 text-primary" />
                <h3 className="font-medium text-sm">Check Product</h3>
              </Link>
              <Link href="/assistant" className="bg-card border border-card-border p-5 rounded-3xl flex-1 flex flex-col justify-center hover-elevate">
                <Sparkles size={24} className="mb-3 text-primary" />
                <h3 className="font-medium text-sm">Ask AI</h3>
              </Link>
            </div>
          </div>
        </div>

        {/* Middle Section */}
        <div className="grid lg:grid-cols-2 gap-6">
          <div className="bg-card border border-card-border p-6 rounded-3xl hover-elevate">
            <div className="flex justify-between items-center mb-6">
              <h3 className="font-medium">Latest Analysis Summary</h3>
              <Link href="/scan/report" className="text-sm text-primary font-medium flex items-center gap-1">
                Full Report <ArrowRight size={14} />
              </Link>
            </div>
            <div className="flex flex-col sm:flex-row gap-8 items-center">
              <div className="w-32 h-40 bg-muted/50 rounded-full shrink-0 flex items-center justify-center border-4 border-background shadow-inner">
                {/* Mock Face SVG Outline */}
                <svg viewBox="0 0 100 120" className="w-20 h-24 text-muted-foreground/30 opacity-50" fill="currentColor">
                  <ellipse cx="50" cy="60" rx="40" ry="55" />
                </svg>
              </div>
              <div className="flex-1 w-full space-y-4">
                <MetricBar label="Acne Activity" value={72} status="Moderate" colorClass="bg-amber-500" />
                <MetricBar label="Pigmentation" value={61} status="Good" colorClass="bg-emerald-500" />
                <MetricBar label="Hydration" value={85} status="Excellent" colorClass="bg-blue-500" />
                <MetricBar label="Aging" value={78} status="Good" colorClass="bg-emerald-500" />
              </div>
            </div>
          </div>

          <div>
            <div className="flex justify-between items-center mb-4 px-2">
              <h3 className="font-medium">Top Matches For You</h3>
              <Link href="/products" className="text-sm text-primary font-medium flex items-center gap-1">
                See all <ArrowRight size={14} />
              </Link>
            </div>
            <div className="flex gap-4 overflow-x-auto pb-4 snap-x snap-mandatory hide-scrollbar">
              {mockProducts.slice(0, 3).map(product => (
                <div key={product.id} className="min-w-[240px] snap-start flex-1">
                  <ProductCard product={product} />
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Bottom Section */}
        <div>
          <h3 className="font-medium mb-4 px-2">Community Highlights</h3>
          <div className="grid md:grid-cols-2 gap-6">
            {mockPosts.slice(0, 2).map(post => (
              <PostCard key={post.id} post={post} />
            ))}
          </div>
        </div>
      </div>
    </AppLayout>
  );
}

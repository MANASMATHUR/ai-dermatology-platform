import React, { useState } from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import { useAppContext } from '@/contexts/AppContext';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Area, AreaChart } from 'recharts';
import { Calendar, TrendingUp, AlertCircle, Sparkles } from 'lucide-react';

const mockChartData = [
  { date: 'May 1', score: 72, acne: 60, hydration: 65 },
  { date: 'May 5', score: 75, acne: 65, hydration: 70 },
  { date: 'May 10', score: 78, acne: 68, hydration: 75 },
  { date: 'May 15', score: 82, acne: 75, hydration: 80 },
  { date: 'May 20', score: 85, acne: 80, hydration: 85 },
  { date: 'May 25', score: 84, acne: 78, hydration: 88 },
  { date: 'May 30', score: 87, acne: 85, hydration: 91 },
];

export default function ProgressPage() {
  const { scans } = useAppContext();
  const [timeRange, setTimeRange] = useState('30d');

  return (
    <AppLayout>
      <SEO title="Progress Tracker" noIndex={true} />
      <div className="p-6 md:p-10 max-w-6xl mx-auto space-y-10">
        
        <header className="flex flex-col md:flex-row justify-between items-start md:items-end gap-6 border-b border-border pb-6">
          <div>
            <h1 className="font-serif text-3xl md:text-4xl mb-2">Skin Progress</h1>
            <p className="text-muted-foreground">Track your journey over time.</p>
          </div>
          <div className="flex bg-muted rounded-lg p-1">
            {['7d', '30d', '90d', 'All'].map(range => (
              <button
                key={range}
                onClick={() => setTimeRange(range)}
                className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${
                  timeRange === range ? 'bg-background shadow-sm text-foreground' : 'text-muted-foreground hover:text-foreground'
                }`}
              >
                {range}
              </button>
            ))}
          </div>
        </header>

        {/* Main Chart */}
        <div className="bg-card border border-card-border p-6 md:p-8 rounded-3xl">
          <div className="flex items-center justify-between mb-8">
            <div>
              <h3 className="font-serif text-xl mb-1">Overall Health Score</h3>
              <div className="flex items-center gap-2 text-sm font-medium text-green-600">
                <TrendingUp size={16} /> +15 points in 30 days
              </div>
            </div>
            <div className="text-right">
              <div className="text-4xl font-serif">87</div>
              <div className="text-sm text-muted-foreground">Current Score</div>
            </div>
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={mockChartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <defs>
                  <linearGradient id="colorScore" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="var(--color-primary)" stopOpacity={0.3}/>
                    <stop offset="95%" stopColor="var(--color-primary)" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--color-border)" />
                <XAxis dataKey="date" axisLine={false} tickLine={false} tick={{ fontSize: 12, fill: 'var(--color-muted-foreground)' }} dy={10} />
                <YAxis domain={['dataMin - 10', 'dataMax + 10']} axisLine={false} tickLine={false} tick={{ fontSize: 12, fill: 'var(--color-muted-foreground)' }} />
                <Tooltip 
                  contentStyle={{ borderRadius: '12px', border: '1px solid var(--color-border)', backgroundColor: 'var(--color-card)', boxShadow: 'var(--shadow-md)' }}
                />
                <Area type="monotone" dataKey="score" stroke="var(--color-primary)" strokeWidth={3} fillOpacity={1} fill="url(#colorScore)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Mini Charts & Insights */}
        <div className="grid md:grid-cols-3 gap-6">
          <div className="md:col-span-2 grid sm:grid-cols-2 gap-6">
            <div className="bg-card border border-card-border p-6 rounded-3xl">
              <h4 className="font-medium mb-4 text-sm text-muted-foreground">Hydration Trend</h4>
              <div className="h-24">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={mockChartData}>
                    <Line type="monotone" dataKey="hydration" stroke="#3b82f6" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
            <div className="bg-card border border-card-border p-6 rounded-3xl">
              <h4 className="font-medium mb-4 text-sm text-muted-foreground">Acne Reduction</h4>
              <div className="h-24">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={mockChartData}>
                    <Line type="monotone" dataKey="acne" stroke="#f59e0b" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="bg-primary/5 border border-primary/20 p-6 rounded-3xl flex flex-col justify-center">
            <div className="w-10 h-10 bg-primary/10 rounded-full flex items-center justify-center mb-4">
              <Sparkles size={20} className="text-primary" />
            </div>
            <h3 className="font-medium text-lg mb-2 text-primary-foreground dark:text-primary">Key Insight</h3>
            <p className="text-sm text-foreground/80 leading-relaxed">
              Your consistent morning routine correlates with a 26% increase in hydration over the past 30 days. Keep it up!
            </p>
          </div>
        </div>

        {/* Photo Grid */}
        <div>
          <h3 className="font-serif text-2xl mb-6">Scan History</h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-4">
            {mockChartData.slice().reverse().map((data, i) => (
              <div key={i} className="group cursor-pointer">
                <div className="aspect-square bg-muted rounded-2xl mb-2 overflow-hidden relative">
                  <div className="absolute inset-0 bg-black/20 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center">
                    <span className="text-white font-medium bg-black/40 px-3 py-1 rounded-full backdrop-blur-sm">Score: {data.score}</span>
                  </div>
                  {/* Mock face image based on index to differentiate */}
                  <img src={`https://images.unsplash.com/photo-1515377905703-c4788e51af15?auto=format&fit=crop&q=80&w=200&sat=${i*10}`} className="w-full h-full object-cover mix-blend-multiply opacity-80" alt="Scan" />
                </div>
                <p className="text-sm font-medium">{data.date}</p>
              </div>
            ))}
          </div>
        </div>

      </div>
    </AppLayout>
  );
}

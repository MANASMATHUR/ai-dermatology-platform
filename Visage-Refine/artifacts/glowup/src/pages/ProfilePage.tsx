import React, { useState } from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import { useAppContext } from '@/contexts/AppContext';
import ProductCard from '@/components/ProductCard';
import MetricBar from '@/components/MetricBar';
import EmptyState from '@/components/EmptyState';
import { User, Settings, Edit3, Heart, Package } from 'lucide-react';
import { Link } from 'wouter';

export default function ProfilePage() {
  const { profile, savedProducts } = useAppContext();
  const [activeTab, setActiveTab] = useState('overview');

  const getInitials = (name: string) => name ? name.split(' ').map(n => n[0]).join('').substring(0, 2).toUpperCase() : 'GU';

  return (
    <AppLayout>
      <SEO title="My Profile" noIndex={true} />
      <div className="p-6 md:p-10 max-w-5xl mx-auto">
        
        <div className="bg-card border border-card-border rounded-3xl p-8 mb-8 flex flex-col md:flex-row items-center md:items-start gap-8 relative overflow-hidden">
          <div className="absolute top-0 right-0 w-64 h-64 bg-primary/5 rounded-full blur-3xl -mr-10 -mt-10 pointer-events-none"></div>
          
          <div className="w-32 h-32 bg-primary/20 text-primary rounded-full flex items-center justify-center text-4xl font-serif shrink-0 border-4 border-background shadow-lg z-10">
            {getInitials(profile.name)}
          </div>
          
          <div className="flex-1 text-center md:text-left z-10">
            <h1 className="font-serif text-3xl mb-1">{profile.name || 'User'}</h1>
            <p className="text-muted-foreground mb-4">Joined May 2026 • {profile.climate || 'No location set'}</p>
            
            <div className="flex flex-wrap justify-center md:justify-start gap-2 mb-6">
              <span className="px-3 py-1 bg-primary/10 text-primary border border-primary/20 rounded-full text-xs font-medium uppercase tracking-wider">
                {profile.skinType || 'Unknown Type'} Skin
              </span>
              {profile.concerns.slice(0, 2).map(c => (
                <span key={c} className="px-3 py-1 bg-muted border border-border text-foreground rounded-full text-xs font-medium">
                  {c}
                </span>
              ))}
            </div>

            <div className="flex items-center justify-center md:justify-start gap-4">
              <Link href="/settings" className="px-5 py-2.5 bg-background border border-border rounded-xl text-sm font-medium hover:bg-muted transition-colors flex items-center gap-2">
                <Edit3 size={16} /> Edit Profile
              </Link>
            </div>
          </div>
        </div>

        {/* Tabs */}
        <div className="flex border-b border-border mb-8 overflow-x-auto hide-scrollbar">
          {[
            { id: 'overview', label: 'Overview' },
            { id: 'saved', label: 'Saved Products' },
            { id: 'history', label: 'Scan History' }
          ].map(tab => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`px-6 py-4 text-sm font-medium whitespace-nowrap border-b-2 transition-colors ${
                activeTab === tab.id ? 'border-primary text-foreground' : 'border-transparent text-muted-foreground hover:text-foreground'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Tab Content */}
        {activeTab === 'overview' && (
          <div className="grid md:grid-cols-2 gap-6">
            <div className="bg-card border border-card-border p-6 rounded-3xl">
              <h3 className="font-medium mb-6">Current Skin Baseline</h3>
              <div className="space-y-5">
                <MetricBar label="Overall Score" value={87} colorClass="bg-primary" />
                <MetricBar label="Hydration" value={91} colorClass="bg-blue-500" />
                <MetricBar label="Clarity" value={72} colorClass="bg-emerald-500" />
              </div>
            </div>
            
            <div className="bg-card border border-card-border p-6 rounded-3xl">
              <h3 className="font-medium mb-6">Ingredients to Avoid</h3>
              {profile.avoidIngredients && profile.avoidIngredients.length > 0 ? (
                <div className="flex flex-wrap gap-2">
                  {profile.avoidIngredients.map(ing => (
                    <span key={ing} className="px-3 py-1.5 bg-destructive/10 text-destructive rounded-lg text-sm font-medium border border-destructive/20">
                      {ing}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">No ingredients marked to avoid.</p>
              )}
            </div>
          </div>
        )}

        {activeTab === 'saved' && (
          <div>
            {savedProducts.length > 0 ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
                {savedProducts.map(product => (
                  <ProductCard key={product.id} product={product} />
                ))}
              </div>
            ) : (
              <EmptyState 
                icon={Heart} 
                title="No saved products yet" 
                description="When you find products you love or want to try, save them here for easy access."
                actionLabel="Discover Products"
                onAction={() => window.location.href = '/products'}
              />
            )}
          </div>
        )}

        {activeTab === 'history' && (
          <EmptyState 
            icon={Package} 
            title="Scan history is empty" 
            description="Take your first skin scan to establish your baseline and start tracking progress."
            actionLabel="Take a Scan"
            onAction={() => window.location.href = '/scan'}
          />
        )}

      </div>
    </AppLayout>
  );
}

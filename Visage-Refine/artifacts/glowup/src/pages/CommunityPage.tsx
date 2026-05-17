import React, { useState } from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import PostCard from '@/components/PostCard';
import { mockPosts } from '@/lib/mockData';
import { Plus, Search } from 'lucide-react';
import { useToast } from '@/hooks/use-toast';

const FILTERS = ['All', 'Before/After', 'Routine', 'Question', 'Review'];

export default function CommunityPage() {
  const [activeFilter, setActiveFilter] = useState('All');
  const { toast } = useToast();

  const handleCreatePost = () => {
    toast({
      title: "Create Post",
      description: "Post creation modal will open here.",
    });
  };

  const filteredPosts = mockPosts.filter(p => 
    activeFilter === 'All' || p.type.includes(activeFilter) || p.type === activeFilter
  );

  return (
    <AppLayout>
      <SEO title="Community" noIndex={true} />
      <div className="p-6 md:p-10 max-w-4xl mx-auto">
        <header className="flex flex-col md:flex-row justify-between md:items-end gap-6 mb-8">
          <div>
            <h1 className="font-serif text-3xl md:text-4xl mb-2">Community</h1>
            <p className="text-muted-foreground">Share journeys, routines, and questions.</p>
          </div>
          <button 
            onClick={handleCreatePost}
            className="bg-primary text-primary-foreground px-6 py-3 rounded-full font-medium flex items-center gap-2 hover:opacity-90 transition-opacity w-full md:w-auto justify-center"
          >
            <Plus size={18} /> New Post
          </button>
        </header>

        <div className="flex gap-2 overflow-x-auto pb-4 mb-6 hide-scrollbar">
          {FILTERS.map(filter => (
            <button
              key={filter}
              onClick={() => setActiveFilter(filter)}
              className={`px-5 py-2 rounded-full text-sm font-medium whitespace-nowrap transition-colors ${
                activeFilter === filter 
                  ? 'bg-primary text-primary-foreground' 
                  : 'bg-card border border-border text-foreground hover:border-primary/50'
              }`}
            >
              {filter}
            </button>
          ))}
        </div>

        <div className="space-y-6">
          {filteredPosts.map(post => (
            <PostCard key={post.id} post={post} />
          ))}
        </div>
      </div>
    </AppLayout>
  );
}

import React, { useState } from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import DermatologistCard from '@/components/DermatologistCard';
import { mockDermatologists } from '@/lib/mockData';
import { useToast } from '@/hooks/use-toast';
import { Filter } from 'lucide-react';

const FILTERS = ['All', 'Acne', 'Anti-aging', 'Eczema', 'Skin of Color'];

export default function DermatologistPage() {
  const [activeFilter, setActiveFilter] = useState('All');
  const { toast } = useToast();

  const handleBook = (doctorName: string) => {
    toast({
      title: "Booking Initiated",
      description: `Opening calendar for ${doctorName}. Your scan report will be shared automatically.`,
    });
  };

  const filteredDocs = mockDermatologists.filter(d => 
    activeFilter === 'All' || d.specialties.includes(activeFilter)
  );

  return (
    <AppLayout>
      <SEO
        title="Find a Dermatologist — Connect with Board-Certified Skin Experts"
        description="Browse board-certified dermatologists who can review your GlowUp AI skin report and provide professional guidance. Book virtual or in-person consultations."
        canonical="/dermatologists"
        keywords="find dermatologist online, board certified dermatologist, skin doctor virtual consultation, dermatologist near me"
      />
      <div className="p-6 md:p-10 max-w-6xl mx-auto">
        <header className="mb-10">
          <h1 className="font-serif text-3xl md:text-4xl mb-2">Expert Network</h1>
          <p className="text-muted-foreground max-w-2xl">
            Connect with board-certified dermatologists. Your GlowUp scan data is securely shared to make your consultation more effective.
          </p>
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
          <button className="flex items-center gap-2 px-5 py-2 rounded-full text-sm font-medium border border-border bg-card hover:bg-muted ml-auto">
            <Filter size={14} /> More Filters
          </button>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
          {filteredDocs.map(doc => (
            <DermatologistCard 
              key={doc.id} 
              doctor={doc} 
              onBook={() => handleBook(doc.name)} 
            />
          ))}
        </div>
      </div>
    </AppLayout>
  );
}

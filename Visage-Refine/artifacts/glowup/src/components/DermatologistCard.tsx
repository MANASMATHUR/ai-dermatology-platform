import React, { useState } from 'react';
import { Star, Calendar, Clock, ChevronRight } from 'lucide-react';

interface DermatologistCardProps {
  doctor: {
    id: string;
    name: string;
    image: string;
    credentials: string;
    specialties: string[];
    experience: number;
    price: number;
    nextAvailable: string;
    rating: number;
  };
  onBook: () => void;
}

export default function DermatologistCard({ doctor, onBook }: DermatologistCardProps) {
  return (
    <div className="bg-card border border-card-border rounded-3xl p-5 flex flex-col hover-elevate transition-all">
      <div className="flex items-start gap-4 mb-4">
        <div className="relative">
          <img src={doctor.image} alt={doctor.name} className="w-16 h-16 rounded-full object-cover border-2 border-background shadow-sm" />
          <div className="absolute -bottom-1 -right-1 bg-background rounded-full p-0.5">
            <div className="w-3 h-3 bg-green-500 rounded-full border-2 border-background"></div>
          </div>
        </div>
        <div className="flex-1">
          <div className="flex items-center justify-between">
            <h3 className="font-serif text-lg leading-tight">{doctor.name}</h3>
            <div className="flex items-center gap-1 text-sm font-medium">
              <Star size={14} className="fill-primary text-primary" />
              {doctor.rating.toFixed(1)}
            </div>
          </div>
          <p className="text-sm text-muted-foreground mt-0.5">{doctor.credentials} • {doctor.experience} yrs exp</p>
        </div>
      </div>

      <div className="flex flex-wrap gap-1.5 mb-5">
        {doctor.specialties.map(spec => (
          <span key={spec} className="text-[10px] bg-muted text-muted-foreground px-2 py-1 rounded-md font-medium uppercase tracking-wider">
            {spec}
          </span>
        ))}
      </div>

      <div className="mt-auto grid grid-cols-2 gap-4 py-4 border-y border-border mb-4">
        <div>
          <span className="text-xs text-muted-foreground block mb-1">Next Available</span>
          <div className="flex items-center gap-1.5 text-sm font-medium">
            <Calendar size={14} className="text-primary" />
            {doctor.nextAvailable}
          </div>
        </div>
        <div>
          <span className="text-xs text-muted-foreground block mb-1">Consultation</span>
          <div className="flex items-center gap-1.5 text-sm font-medium">
            <Clock size={14} className="text-primary" />
            ${doctor.price} / 30m
          </div>
        </div>
      </div>

      <button 
        onClick={onBook}
        className="w-full bg-primary text-primary-foreground py-2.5 rounded-xl text-sm font-medium hover:opacity-90 transition-opacity flex items-center justify-center gap-2"
      >
        Book Consultation
        <ChevronRight size={16} />
      </button>
    </div>
  );
}

import React from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import { useAppContext } from '@/contexts/AppContext';
import { useToast } from '@/hooks/use-toast';
import { LogOut, Trash2, Bell, Lock, User as UserIcon } from 'lucide-react';
import { useLocation } from 'wouter';

export default function SettingsPage() {
  const { profile, logout } = useAppContext();
  const { toast } = useToast();
  const [, setLocation] = useLocation();

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    toast({ title: "Settings saved", description: "Your preferences have been updated." });
  };

  const handleLogout = () => {
    logout();
    setLocation('/');
  };

  return (
    <AppLayout>
      <SEO title="Settings" noIndex={true} />
      <div className="p-6 md:p-10 max-w-3xl mx-auto pb-20">
        <header className="mb-10">
          <h1 className="font-serif text-3xl md:text-4xl mb-2">Settings</h1>
          <p className="text-muted-foreground">Manage your account and preferences.</p>
        </header>

        <div className="space-y-8">
          
          <section>
            <div className="flex items-center gap-2 mb-4 text-primary">
              <UserIcon size={18} />
              <h2 className="font-medium">Account Details</h2>
            </div>
            <div className="bg-card border border-card-border rounded-3xl p-6">
              <form onSubmit={handleSave} className="space-y-4">
                <div className="grid md:grid-cols-2 gap-4">
                  <div className="space-y-1.5">
                    <label className="text-sm font-medium">Name</label>
                    <input 
                      type="text" 
                      defaultValue={profile.name}
                      className="w-full px-4 py-2.5 rounded-xl border border-input bg-background focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <label className="text-sm font-medium">Email</label>
                    <input 
                      type="email" 
                      defaultValue="user@example.com"
                      className="w-full px-4 py-2.5 rounded-xl border border-input bg-background focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary"
                    />
                  </div>
                </div>
                <div className="pt-4 flex justify-end">
                  <button type="submit" className="bg-primary text-primary-foreground px-6 py-2.5 rounded-xl text-sm font-medium hover:opacity-90 transition-opacity">
                    Save Changes
                  </button>
                </div>
              </form>
            </div>
          </section>

          <section>
            <div className="flex items-center gap-2 mb-4 text-primary">
              <Bell size={18} />
              <h2 className="font-medium">Notifications</h2>
            </div>
            <div className="bg-card border border-card-border rounded-3xl p-6 space-y-6">
              <div className="flex items-center justify-between">
                <div>
                  <h4 className="font-medium text-sm mb-1">Daily Routine Reminders</h4>
                  <p className="text-xs text-muted-foreground">Push notifications for morning and evening routines.</p>
                </div>
                <label className="relative inline-flex items-center cursor-pointer">
                  <input type="checkbox" className="sr-only peer" defaultChecked />
                  <div className="w-11 h-6 bg-muted peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-primary"></div>
                </label>
              </div>
              <div className="flex items-center justify-between">
                <div>
                  <h4 className="font-medium text-sm mb-1">Weekly Skin Report</h4>
                  <p className="text-xs text-muted-foreground">Email summary of your skin progress.</p>
                </div>
                <label className="relative inline-flex items-center cursor-pointer">
                  <input type="checkbox" className="sr-only peer" defaultChecked />
                  <div className="w-11 h-6 bg-muted peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-primary"></div>
                </label>
              </div>
            </div>
          </section>

          <section>
            <div className="flex items-center gap-2 mb-4 text-primary">
              <Lock size={18} />
              <h2 className="font-medium">Privacy & Data</h2>
            </div>
            <div className="bg-card border border-card-border rounded-3xl p-6 space-y-6">
              <div className="flex items-center justify-between">
                <div>
                  <h4 className="font-medium text-sm mb-1">Share Data with Dermatologist</h4>
                  <p className="text-xs text-muted-foreground">Automatically share scan history when booking consultations.</p>
                </div>
                <label className="relative inline-flex items-center cursor-pointer">
                  <input type="checkbox" className="sr-only peer" defaultChecked />
                  <div className="w-11 h-6 bg-muted peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-primary"></div>
                </label>
              </div>
            </div>
          </section>

          <section>
            <h2 className="font-medium text-destructive mb-4 px-2">Danger Zone</h2>
            <div className="bg-destructive/5 border border-destructive/20 rounded-3xl p-6 space-y-4">
              <button 
                onClick={handleLogout}
                className="w-full flex items-center justify-between p-4 bg-background border border-border rounded-xl text-foreground hover:bg-muted transition-colors"
              >
                <div className="flex items-center gap-3">
                  <LogOut size={18} className="text-muted-foreground" />
                  <span className="font-medium">Log out</span>
                </div>
              </button>
              <button 
                className="w-full flex items-center justify-between p-4 bg-background border border-destructive rounded-xl text-destructive hover:bg-destructive hover:text-destructive-foreground transition-colors"
              >
                <div className="flex items-center gap-3">
                  <Trash2 size={18} />
                  <span className="font-medium">Delete Account</span>
                </div>
              </button>
            </div>
          </section>

        </div>
      </div>
    </AppLayout>
  );
}

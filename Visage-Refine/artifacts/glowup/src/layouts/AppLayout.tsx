import React from 'react';
import { Link, useLocation } from 'wouter';
import { Home, Camera, Search, MessageCircle, User, Activity, CheckSquare, Stethoscope, Users, Settings, LogOut, Bell, FlaskConical, Archive, FlaskRound, AlertTriangle } from 'lucide-react';
import { useAppContext } from '@/contexts/AppContext';

export default function AppLayout({ children }: { children: React.ReactNode }) {
  const [location] = useLocation();
  const { profile, logout } = useAppContext();

  const getInitials = (name: string) => name ? name.split(' ').map(n => n[0]).join('').substring(0, 2).toUpperCase() : 'GU';

  const NavItem = ({ path, icon: Icon, label }: { path: string, icon: any, label: string }) => {
    const isActive = location === path || location.startsWith(`${path}/`);
    return (
      <Link href={path} className={`flex items-center gap-3 px-3 py-2 rounded-xl transition-colors ${isActive ? 'bg-primary text-primary-foreground font-medium' : 'text-sidebar-foreground hover:bg-sidebar-accent'}`}>
        <Icon size={18} className={isActive ? 'text-primary-foreground' : 'text-muted-foreground'} />
        <span>{label}</span>
      </Link>
    );
  };

  const NavGroup = ({ title, children }: { title: string, children: React.ReactNode }) => (
    <div className="mb-4">
      <div className="text-xs uppercase tracking-wider text-muted-foreground px-3 py-2 font-medium">
        {title}
      </div>
      <div className="space-y-1">
        {children}
      </div>
    </div>
  );

  const mobileNav = [
    { name: 'Home', path: '/dashboard', icon: Home },
    { name: 'Scan', path: '/scan', icon: Camera },
    { name: 'Discover', path: '/products', icon: Search },
    { name: 'Assistant', path: '/assistant', icon: MessageCircle },
    { name: 'Profile', path: '/profile', icon: User },
  ];

  return (
    <div className="flex h-[100dvh] w-full bg-background overflow-hidden text-foreground">
      {/* Desktop Sidebar */}
      <aside className="hidden md:flex flex-col w-64 bg-sidebar border-r border-sidebar-border shrink-0">
        <div className="p-6 pb-2">
          <Link href="/dashboard" className="flex items-center gap-2">
            <span className="font-serif text-2xl tracking-tight text-primary">GlowUp</span>
          </Link>
        </div>

        <nav className="flex-1 px-4 overflow-y-auto pb-4 pt-4">
          <NavGroup title="Main">
            <NavItem path="/dashboard" icon={Home} label="Dashboard" />
            <NavItem path="/scan" icon={Camera} label="Skin Scan" />
            <NavItem path="/assistant" icon={MessageCircle} label="AI Assistant" />
            <NavItem path="/progress" icon={Activity} label="Progress" />
          </NavGroup>

          <NavGroup title="Products">
            <NavItem path="/products" icon={Search} label="Discover" />
            <NavItem path="/products/analyze" icon={FlaskConical} label="Product Analyzer" />
            <NavItem path="/shelf" icon={Archive} label="My Shelf" />
            <NavItem path="/ingredients" icon={FlaskRound} label="Ingredients" />
          </NavGroup>

          <NavGroup title="Routines">
            <NavItem path="/routine" icon={CheckSquare} label="My Routine" />
            <NavItem path="/routine/conflicts" icon={AlertTriangle} label="Routine Conflicts" />
          </NavGroup>

          <NavGroup title="Connect">
            <NavItem path="/dermatologists" icon={Stethoscope} label="Dermatologists" />
            <NavItem path="/community" icon={Users} label="Community" />
          </NavGroup>

          <NavGroup title="Account">
            <NavItem path="/profile" icon={User} label="Profile" />
            <NavItem path="/settings" icon={Settings} label="Settings" />
          </NavGroup>
        </nav>

        <div className="p-4 mt-auto border-t border-sidebar-border bg-sidebar shrink-0">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-10 h-10 rounded-full bg-primary/20 flex items-center justify-center text-primary font-medium shrink-0">
              {getInitials(profile.name)}
            </div>
            <div className="flex-1 overflow-hidden">
              <p className="text-sm font-medium truncate">{profile.name || 'User'}</p>
              <p className="text-xs text-muted-foreground truncate">Skin Score: 87</p>
            </div>
          </div>
          <button onClick={() => { logout(); window.location.href = '/'; }} className="flex items-center gap-3 px-3 py-2 w-full rounded-xl text-sidebar-foreground hover:bg-sidebar-accent transition-colors text-left">
            <LogOut size={18} className="text-muted-foreground" />
            <span className="text-sm">Log out</span>
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 flex flex-col h-[100dvh] overflow-hidden relative">
        {/* Mobile Top Bar */}
        <header className="md:hidden flex items-center justify-between p-4 bg-background border-b border-border shrink-0 z-10">
          <span className="font-serif text-xl text-primary">GlowUp</span>
          <div className="flex items-center gap-4">
            <Bell size={20} className="text-muted-foreground" />
            <div className="w-8 h-8 rounded-full bg-primary/20 flex items-center justify-center text-primary font-medium text-xs">
              {getInitials(profile.name)}
            </div>
          </div>
        </header>

        {/* Scrollable Content */}
        <div className="flex-1 overflow-y-auto pb-20 md:pb-0 relative bg-background">
          {children}
        </div>

        {/* Mobile Bottom Nav */}
        <nav className="md:hidden fixed bottom-0 left-0 right-0 bg-background/80 backdrop-blur-xl border-t border-border flex justify-around p-2 pb-safe shrink-0 z-50">
          {mobileNav.map((item) => {
            const Icon = item.icon;
            const isActive = location === item.path || location.startsWith(`${item.path}/`);
            return (
              <Link key={item.name} href={item.path} className={`flex flex-col items-center gap-1 p-2 rounded-xl min-w-14 ${isActive ? 'text-primary' : 'text-muted-foreground'}`}>
                <Icon size={20} />
                <span className="text-[10px] font-medium">{item.name}</span>
              </Link>
            );
          })}
        </nav>
      </main>
    </div>
  );
}

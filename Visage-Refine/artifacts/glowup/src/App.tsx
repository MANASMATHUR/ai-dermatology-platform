import { Switch, Route, Router as WouterRouter } from "wouter";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "@/components/ui/toaster";
import { TooltipProvider } from "@/components/ui/tooltip";
import { AppProvider, useAppContext } from "@/contexts/AppContext";

import LandingPage from "@/pages/LandingPage";
import LoginPage from "@/pages/LoginPage";
import SignupPage from "@/pages/SignupPage";
import ForgotPasswordPage from "@/pages/ForgotPasswordPage";
import OnboardingPage from "@/pages/OnboardingPage";
import DashboardPage from "@/pages/DashboardPage";
import ScanPage from "@/pages/ScanPage";
import ScanReportPage from "@/pages/ScanReportPage";
import DiscoverPage from "@/pages/DiscoverPage";
import ProductAnalyzerPage from "@/pages/ProductAnalyzerPage";
import RoutinePage from "@/pages/RoutinePage";
import ProgressPage from "@/pages/ProgressPage";
import AssistantPage from "@/pages/AssistantPage";
import DermatologistPage from "@/pages/DermatologistPage";
import CommunityPage from "@/pages/CommunityPage";
import ProfilePage from "@/pages/ProfilePage";
import SettingsPage from "@/pages/SettingsPage";
import ShelfPage from "@/pages/ShelfPage";
import IngredientsPage from "@/pages/IngredientsPage";
import RouteConflictsPage from "@/pages/RouteConflictsPage";
import NotFound from "@/pages/not-found";

const queryClient = new QueryClient();

const ProtectedRoute = ({ component: Component, ...rest }: any) => {
  const { isLoggedIn } = useAppContext();
  return <Component {...rest} />;
};

function Router() {
  return (
    <Switch>
      <Route path="/" component={LandingPage} />
      <Route path="/login" component={LoginPage} />
      <Route path="/signup" component={SignupPage} />
      <Route path="/forgot-password" component={ForgotPasswordPage} />
      <Route path="/onboarding" component={OnboardingPage} />
      
      <Route path="/dashboard"><ProtectedRoute component={DashboardPage} /></Route>
      <Route path="/scan"><ProtectedRoute component={ScanPage} /></Route>
      <Route path="/scan/report"><ProtectedRoute component={ScanReportPage} /></Route>
      <Route path="/products"><ProtectedRoute component={DiscoverPage} /></Route>
      <Route path="/products/analyze"><ProtectedRoute component={ProductAnalyzerPage} /></Route>
      <Route path="/shelf"><ProtectedRoute component={ShelfPage} /></Route>
      <Route path="/ingredients"><ProtectedRoute component={IngredientsPage} /></Route>
      <Route path="/routine"><ProtectedRoute component={RoutinePage} /></Route>
      <Route path="/routine/conflicts"><ProtectedRoute component={RouteConflictsPage} /></Route>
      <Route path="/progress"><ProtectedRoute component={ProgressPage} /></Route>
      <Route path="/assistant"><ProtectedRoute component={AssistantPage} /></Route>
      <Route path="/dermatologists"><ProtectedRoute component={DermatologistPage} /></Route>
      <Route path="/community"><ProtectedRoute component={CommunityPage} /></Route>
      <Route path="/profile"><ProtectedRoute component={ProfilePage} /></Route>
      <Route path="/settings"><ProtectedRoute component={SettingsPage} /></Route>

      <Route component={NotFound} />
    </Switch>
  );
}

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <AppProvider>
          <WouterRouter base={import.meta.env.BASE_URL.replace(/\/$/, "")}>
            <Router />
          </WouterRouter>
          <Toaster />
        </AppProvider>
      </TooltipProvider>
    </QueryClientProvider>
  );
}

export default App;

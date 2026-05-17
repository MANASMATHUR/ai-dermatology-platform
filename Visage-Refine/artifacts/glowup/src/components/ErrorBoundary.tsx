import { Component, type ReactNode, type ErrorInfo } from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

interface Props {
  children: ReactNode;
  fallback?: ReactNode;
}

interface State {
  hasError: boolean;
  errorId: string | null;
}

export default class ErrorBoundary extends Component<Props, State> {
  constructor(props: Props) {
    super(props);
    this.state = { hasError: false, errorId: null };
  }

  static getDerivedStateFromError(): State {
    return {
      hasError: true,
      errorId: `err_${Date.now().toString(36)}`,
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    const safeMessage = error.message?.slice(0, 200) ?? 'Unknown error';
    const safeComponent = info.componentStack?.slice(0, 500) ?? '';
    console.error('[ErrorBoundary]', { errorId: this.state.errorId, message: safeMessage, component: safeComponent });
  }

  handleReset = () => {
    this.setState({ hasError: false, errorId: null });
  };

  render() {
    if (this.state.hasError) {
      if (this.props.fallback) return this.props.fallback;

      return (
        <div
          role="alert"
          aria-live="assertive"
          className="min-h-[400px] flex flex-col items-center justify-center p-8 text-center"
        >
          <div className="w-16 h-16 bg-destructive/10 rounded-full flex items-center justify-center mb-6">
            <AlertTriangle className="text-destructive" size={28} aria-hidden="true" />
          </div>
          <h2 className="font-serif text-2xl mb-2">Something went wrong</h2>
          <p className="text-muted-foreground mb-2 max-w-sm">
            An unexpected error occurred. Your data is safe. Please try refreshing the page.
          </p>
          {this.state.errorId && (
            <p className="text-xs text-muted-foreground/60 mb-6 font-mono">
              Ref: {this.state.errorId}
            </p>
          )}
          <button
            onClick={this.handleReset}
            className="flex items-center gap-2 px-6 py-3 bg-primary text-primary-foreground rounded-xl font-medium hover:opacity-90 transition-opacity"
          >
            <RefreshCw size={16} aria-hidden="true" />
            Try again
          </button>
        </div>
      );
    }

    return this.props.children;
  }
}

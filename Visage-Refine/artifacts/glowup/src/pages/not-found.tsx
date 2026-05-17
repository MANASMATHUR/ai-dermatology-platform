import { Link } from "wouter";
import { AlertCircle } from "lucide-react";
import PublicLayout from "@/layouts/PublicLayout";

export default function NotFound() {
  return (
    <PublicLayout>
      <div className="flex w-full flex-1 items-center justify-center p-6 bg-background">
        <div className="w-full max-w-md text-center space-y-6">
          <div className="flex justify-center mb-6">
            <div className="w-24 h-24 bg-muted rounded-full flex items-center justify-center">
              <AlertCircle className="h-12 w-12 text-muted-foreground" />
            </div>
          </div>
          <h1 className="text-4xl font-serif text-foreground">404 Page Not Found</h1>
          <p className="text-sm text-muted-foreground">
            The page you are looking for doesn't exist or has been moved.
          </p>
          <Link href="/" className="inline-block bg-primary text-primary-foreground px-8 py-3.5 rounded-full font-medium mt-4 hover:opacity-90 transition-opacity">
            Return Home
          </Link>
        </div>
      </div>
    </PublicLayout>
  );
}

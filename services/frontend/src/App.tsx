import React from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AuthProvider } from "./hooks/useAuth";
import ProtectedRoute from "./components/ProtectedRoute";
import Layout from "./components/Layout";
import LoginPage from "./pages/LoginPage";
import Dashboard from "./pages/Dashboard";
import LiveView from "./pages/LiveView";
import SessionList from "./pages/SessionList";
import SessionDetail from "./pages/SessionDetail";
import TipInitPage from "./pages/TipInitPage";
import ProgressPage from "./pages/ProgressPage";
import TraineesPage from "./pages/TraineesPage";
import ModelsPage from "./pages/ModelsPage";
import HealthPage from "./pages/HealthPage";
import ConfigPage from "./pages/ConfigPage";

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; error: Error | null }
> {
  state = { hasError: false, error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="flex items-center justify-center min-h-screen">
          <div className="text-center p-8">
            <h1 className="text-2xl font-bold text-red-600 mb-4">Something went wrong</h1>
            <p className="text-gray-600 mb-4">{this.state.error?.message}</p>
            <button
              onClick={() => window.location.reload()}
              className="px-4 py-2 bg-blue-600 text-white rounded"
            >
              Reload
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30 * 1000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

export default function App() {
  return (
    <ErrorBoundary>
    <QueryClientProvider client={queryClient}>
      {/* AuthProvider is inside BrowserRouter so it can navigate on 401 */}
      <BrowserRouter>
        <AuthProvider>
          <Routes>
            {/* Public route */}
            <Route path="/login" element={<LoginPage />} />

            {/* Protected routes */}
            <Route
              element={
                <ProtectedRoute>
                  <Layout />
                </ProtectedRoute>
              }
            >
              <Route path="/" element={<Dashboard />} />
              <Route path="/live" element={<LiveView />} />
              <Route path="/sessions" element={<SessionList />} />
              <Route path="/sessions/:id" element={<SessionDetail />} />
              <Route path="/sessions/:id/init" element={<TipInitPage />} />
              <Route path="/progress" element={<ProgressPage />} />
              <Route
                path="/trainees"
                element={
                  <ProtectedRoute allowedRoles={["instructor"]}>
                    <TraineesPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/trainees/:userId/progress"
                element={
                  <ProtectedRoute allowedRoles={["instructor"]}>
                    <ProgressPage />
                  </ProtectedRoute>
                }
              />
              <Route path="/models" element={<ModelsPage />} />
              <Route path="/config" element={<ConfigPage />} />
              <Route path="/health" element={<HealthPage />} />
            </Route>

            {/* Fallback */}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </AuthProvider>
      </BrowserRouter>
    </QueryClientProvider>
    </ErrorBoundary>
  );
}

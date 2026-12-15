import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { WorkspaceProvider } from "./hooks/useWorkspace";
import { AppLayout } from "./layouts/AppLayout";
import { OverviewPage } from "./pages/OverviewPage";
import { DataWorkspacePage } from "./pages/DataWorkspacePage";
import { AgentCommandPage } from "./pages/AgentCommandPage";
import { IntelligencePage } from "./pages/IntelligencePage";
import { AnalystPage } from "./pages/AnalystPage";
import { SimulationPage } from "./pages/SimulationPage";
import { ReportsPage } from "./pages/ReportsPage";
import { SettingsPage } from "./pages/SettingsPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

export const App: React.FC = () => {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <WorkspaceProvider>
          <AppLayout>
            <Routes>
              <Route path="/" element={<OverviewPage />} />
              <Route path="/data" element={<DataWorkspacePage />} />
              <Route path="/agents" element={<AgentCommandPage />} />
              <Route path="/intelligence" element={<IntelligencePage />} />
              <Route path="/analyst" element={<AnalystPage />} />
              <Route path="/simulation" element={<SimulationPage />} />
              <Route path="/reports" element={<ReportsPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </AppLayout>
        </WorkspaceProvider>
      </BrowserRouter>
    </QueryClientProvider>
  );
};

export default App;

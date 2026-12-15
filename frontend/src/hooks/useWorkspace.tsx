import React, { createContext, useContext, useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../services/api";
import type { AnalysisRunDetail, AnalysisRunSummary, DatasetSummary } from "../types/api";

interface WorkspaceContextValue {
  datasets: DatasetSummary[];
  activeDatasetId: string | null;
  setActiveDatasetId: (id: string | null) => void;
  activeDataset: DatasetSummary | null;
  runs: AnalysisRunSummary[];
  activeRunId: string | null;
  setActiveRunId: (id: string | null) => void;
  activeRun: AnalysisRunDetail | null;
  refreshAll: () => void;
}

const WorkspaceContext = createContext<WorkspaceContextValue | undefined>(undefined);

export const WorkspaceProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const queryClient = useQueryClient();
  const [activeDatasetId, setActiveDatasetId] = useState<string | null>(() =>
    localStorage.getItem("datamind_active_dataset")
  );
  const [activeRunId, setActiveRunId] = useState<string | null>(() =>
    localStorage.getItem("datamind_active_run")
  );

  const datasetsQuery = useQuery({
    queryKey: ["datasets"],
    queryFn: api.listDatasets,
    refetchInterval: 8000,
  });

  const datasets = datasetsQuery.data || [];

  useEffect(() => {
    if (datasets.length > 0 && (!activeDatasetId || !datasets.some((d) => d.id === activeDatasetId))) {
      setActiveDatasetId(datasets[0].id);
    }
  }, [datasets, activeDatasetId]);

  useEffect(() => {
    if (activeDatasetId) localStorage.setItem("datamind_active_dataset", activeDatasetId);
  }, [activeDatasetId]);

  useEffect(() => {
    if (activeRunId) localStorage.setItem("datamind_active_run", activeRunId);
  }, [activeRunId]);

  const runsQuery = useQuery({
    queryKey: ["runs", activeDatasetId],
    queryFn: () => (activeDatasetId ? api.listRuns(activeDatasetId) : Promise.resolve([])),
    enabled: Boolean(activeDatasetId),
    refetchInterval: 3000,
  });

  const runs = runsQuery.data || [];

  useEffect(() => {
    if (runs.length > 0 && (!activeRunId || !runs.some((r) => r.id === activeRunId))) {
      setActiveRunId(runs[0].id);
    } else if (runs.length === 0) {
      setActiveRunId(null);
    }
  }, [runs, activeRunId]);

  const activeRunQuery = useQuery({
    queryKey: ["run-detail", activeRunId],
    queryFn: () => (activeRunId ? api.getRun(activeRunId) : Promise.resolve(null)),
    enabled: Boolean(activeRunId),
    refetchInterval: (query) => {
      const data = query.state.data as AnalysisRunDetail | null | undefined;
      return data && (data.status === "queued" || data.status === "running") ? 1200 : false;
    },
  });

  const activeDataset = datasets.find((d) => d.id === activeDatasetId) || null;

  const refreshAll = () => {
    queryClient.invalidateQueries({ queryKey: ["datasets"] });
    queryClient.invalidateQueries({ queryKey: ["runs"] });
    queryClient.invalidateQueries({ queryKey: ["run-detail"] });
    queryClient.invalidateQueries({ queryKey: ["reports"] });
  };

  return (
    <WorkspaceContext.Provider
      value={{
        datasets,
        activeDatasetId,
        setActiveDatasetId,
        activeDataset,
        runs,
        activeRunId,
        setActiveRunId,
        activeRun: activeRunQuery.data || null,
        refreshAll,
      }}
    >
      {children}
    </WorkspaceContext.Provider>
  );
};

export function useWorkspace() {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) throw new Error("useWorkspace must be used inside WorkspaceProvider");
  return ctx;
}

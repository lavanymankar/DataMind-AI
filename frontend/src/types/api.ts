export interface DatasetSummary {
  id: string;
  name: string;
  original_filename: string;
  file_format: string;
  file_size_bytes: number;
  version: number;
  parent_dataset_id: string | null;
  is_cleaned: boolean;
  cleaning_history?: any[];
  row_count: number;
  column_count: number;
  quality_score: number | null;
  created_at: string;
}

export interface ColumnProfile {
  name: string;
  pandas_dtype: string;
  semantic_type: string;
  non_null_count: number;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  unique_ratio: number;
  inconsistent_type_count: number;
  stats?: Record<string, any>;
  histogram?: { bin: string; count: number }[];
  top_values?: { value: string; count: number; pct: number }[];
}

export interface DatasetDetail extends DatasetSummary {
  profile: any;
  columns: ColumnProfile[];
}

export interface AgentExecutionItem {
  id: string;
  agent_key: string;
  agent_name: string;
  responsibility: string;
  stage_order: number;
  dependencies: string[];
  status: "pending" | "running" | "retrying" | "completed" | "failed" | "skipped";
  current_task: string;
  attempt_count: number;
  output_summary: string;
  output: Record<string, any>;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
  duration_ms: number | null;
}

export interface VerifiedFindingItem {
  id: string;
  source_agent: string;
  category: string;
  title: string;
  statement: string;
  severity_or_impact: string;
  metric_name: string | null;
  metric_value: string | null;
  evidence: Record<string, any>;
  verification_status: "verified" | "flagged" | "rejected" | "pending";
  evidence_quality: "high" | "medium" | "low" | "insufficient";
  verification_notes: string;
  confidence: number;
}

export interface AgentMessageItem {
  id: string;
  run_id: string;
  sender: string;
  recipient: string;
  message_type: string;
  content: string;
  payload: Record<string, any>;
  timestamp: string;
}

export interface AnalysisRunDetail {
  id: string;
  dataset_id: string;
  objective: string;
  target_column: string | null;
  status: string;
  current_stage: string;
  progress_pct: number;
  execution_state: Record<string, any>;
  messages: AgentMessageItem[];
  summary: Record<string, any>;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
  duration_ms: number | null;
  agents: AgentExecutionItem[];
  findings: VerifiedFindingItem[];
}

export interface AnalysisRunSummary {
  id: string;
  dataset_id: string;
  objective: string;
  target_column: string | null;
  status: string;
  current_stage: string;
  progress_pct: number;
  duration_ms: number | null;
  summary: Record<string, any>;
  created_at: string;
  completed_at: string | null;
}

export interface CleaningProposal {
  dataset_id: string;
  original_rows: number;
  proposed_rows: number;
  original_missing_cells: number;
  proposed_missing_cells: number;
  duplicate_rows_found: number;
  actions: {
    action_id: string;
    column: string | null;
    issue_type: string;
    severity: string;
    affected_rows: number;
    recommended_strategy: string;
    rationale: string;
    preview_before: any[];
    preview_after: any[];
    destructive: boolean;
  }[];
  before_after_summary: Record<string, any>;
}

export interface NLQueryResult {
  question: string;
  intent: string;
  answer: string;
  execution_timeline: {
    step: string;
    agent: string;
    status: string;
    detail: string;
    duration_ms: number;
  }[];
  verified_findings: {
    title: string;
    metric: string;
    detail: string;
    status: string;
  }[];
  chart: {
    type: "bar" | "line";
    title: string;
    x_key: string;
    y_key: string;
    secondary_y_key?: string;
    data: Record<string, any>[];
  } | null;
  references: {
    dataset_name: string;
    rows_analyzed: number;
    columns_referenced: string[];
    total_duration_ms: number;
    llm_mode: string;
  };
}

export interface ReportSummary {
  id: string;
  run_id: string;
  dataset_id: string;
  title: string;
  executive_summary: string;
  kpis: Record<string, any>;
  has_pdf: boolean;
  has_xlsx: boolean;
  created_at: string;
}

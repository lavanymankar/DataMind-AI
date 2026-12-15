import React from "react";
import { AlertCircle, CheckCircle2, Clock, Loader2, RefreshCw, ShieldCheck } from "lucide-react";

export const StatusBadge: React.FC<{ status: string }> = ({ status }) => {
  const s = (status || "").toLowerCase();
  if (s === "completed" || s === "verified" || s === "high") {
    return (
      <span className="badge-emerald">
        <CheckCircle2 className="w-3 h-3" />
        {status}
      </span>
    );
  }
  if (s === "running") {
    return (
      <span className="badge-indigo">
        <Loader2 className="w-3 h-3 animate-spin" />
        {status}
      </span>
    );
  }
  if (s === "retrying" || s === "flagged" || s === "medium" || s === "queued") {
    return (
      <span className="badge-amber">
        {s === "retrying" ? <RefreshCw className="w-3 h-3 animate-spin" /> : <Clock className="w-3 h-3" />}
        {status}
      </span>
    );
  }
  if (s === "failed" || s === "rejected" || s === "critical") {
    return (
      <span className="badge-rose">
        <AlertCircle className="w-3 h-3" />
        {status}
      </span>
    );
  }
  return <span className="badge-slate">{status}</span>;
};

export const VerificationPill: React.FC<{ status: string; quality?: string }> = ({ status, quality }) => (
  <span
    className={
      status === "verified"
        ? "badge-emerald"
        : status === "rejected"
        ? "badge-rose"
        : "badge-amber"
    }
  >
    <ShieldCheck className="w-3 h-3" />
    {status}
    {quality ? ` · ${quality}` : ""}
  </span>
);

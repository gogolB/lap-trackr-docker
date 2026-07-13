import React from "react";
import type { GradingMode } from "../api/client";

/**
 * Badge indicating how a grading result was produced.
 * Renders nothing for null (authoritative local / legacy results).
 */
export default function GradingModeBadge({ mode }: { mode: GradingMode }) {
  if (mode === "local_degraded") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-400/10 px-2.5 py-1 text-xs font-medium text-amber-400">
        <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
        Preliminary (local)
      </span>
    );
  }
  if (mode === "cloud_full") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-400/10 px-2.5 py-1 text-xs font-medium text-emerald-400">
        <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
        Final (cloud)
      </span>
    );
  }
  return null;
}

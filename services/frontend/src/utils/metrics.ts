/**
 * Shared metric metadata for the six grading metrics, used by the session
 * results view, the progress trends, and the cohort comparison.
 */

export const METRIC_KEYS = [
  "workspace_volume",
  "avg_speed",
  "max_jerk",
  "path_length",
  "economy_of_motion",
  "total_time",
] as const;

export type MetricKey = (typeof METRIC_KEYS)[number];

export const METRIC_LABELS: Record<MetricKey, { label: string; unit: string }> = {
  workspace_volume: { label: "Workspace Volume", unit: "cm³" },
  avg_speed: { label: "Average Speed", unit: "cm/s" },
  max_jerk: { label: "Max Jerk", unit: "cm/s³" },
  path_length: { label: "Path Length", unit: "cm" },
  economy_of_motion: { label: "Economy of Motion", unit: "%" },
  total_time: { label: "Total Time", unit: "s" },
};

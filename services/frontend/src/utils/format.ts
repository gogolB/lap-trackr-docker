/**
 * Shared display formatters. Previously duplicated across Dashboard,
 * SessionList, and SessionDetail.
 */

export function formatDate(
  iso: string,
  style: "short" | "long" = "short"
): string {
  const options: Intl.DateTimeFormatOptions =
    style === "long"
      ? {
          weekday: "long",
          month: "long",
          day: "numeric",
          year: "numeric",
          hour: "2-digit",
          minute: "2-digit",
        }
      : {
          month: "short",
          day: "numeric",
          year: "numeric",
          hour: "2-digit",
          minute: "2-digit",
        };
  return new Date(iso).toLocaleDateString("en-US", options);
}

/** Short date without time, for chart axis ticks. */
export function formatDateTick(iso: string): string {
  return new Date(iso).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
  });
}

export function formatDuration(
  seconds: number | null,
  style: "clock" | "words" = "clock"
): string {
  if (seconds === null || seconds === undefined) return "--:--";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  if (style === "words") return `${mins}m ${secs}s`;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) {
    return "--";
  }
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes;
  let unitIndex = -1;
  do {
    value /= 1024;
    unitIndex += 1;
  } while (value >= 1024 && unitIndex < units.length - 1);
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[unitIndex]}`;
}

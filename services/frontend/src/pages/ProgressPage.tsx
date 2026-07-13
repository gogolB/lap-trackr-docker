import React from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { getTrendsHistory, type TrendSession } from "../api/client";
import { useAuth } from "../hooks/useAuth";
import { METRIC_KEYS, METRIC_LABELS, type MetricKey } from "../utils/metrics";
import { formatDate, formatDateTick } from "../utils/format";

const LINE_COLOR = "#14b8a6"; // teal-500
const HOLLOW_FILL = "#1e293b"; // slate-800 (card background)

interface TrendPoint {
  sessionId: string;
  sessionName: string;
  date: string;
  value: number;
  preliminary: boolean;
}

function buildPoints(sessions: TrendSession[], metric: MetricKey): TrendPoint[] {
  return sessions
    .map((s) => ({
      sessionId: s.session_id,
      sessionName: s.name,
      date: s.started_at,
      value: s.metrics[metric],
      preliminary: s.grading_mode === "local_degraded",
    }))
    .filter((p): p is TrendPoint => p.value !== null && p.value !== undefined);
}

/**
 * Dot renderer: solid teal for final results, hollow (background fill) for
 * preliminary local_degraded results.
 */
function renderTrendDot(props: {
  key?: string;
  cx?: number;
  cy?: number;
  payload?: TrendPoint;
}): React.ReactElement<SVGElement> {
  const { key, cx, cy, payload } = props;
  if (cx === undefined || cy === undefined) {
    return <g key={key} />;
  }
  return (
    <circle
      key={key}
      cx={cx}
      cy={cy}
      r={4}
      stroke={LINE_COLOR}
      strokeWidth={2}
      fill={payload?.preliminary ? HOLLOW_FILL : LINE_COLOR}
    />
  );
}

function TrendTooltip({
  active,
  payload,
  unit,
}: {
  active?: boolean;
  payload?: { payload: TrendPoint }[];
  unit: string;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const point = payload[0].payload;
  return (
    <div className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-sm shadow-lg">
      <p className="font-medium text-white">{point.sessionName}</p>
      <p className="text-xs text-slate-400">{formatDate(point.date)}</p>
      <p className="mt-1 font-mono text-teal-400">
        {point.value.toFixed(2)} {unit}
      </p>
      {point.preliminary && (
        <p className="mt-0.5 text-xs text-amber-400">Preliminary (local)</p>
      )}
      <p className="mt-1 text-xs text-slate-500">Click to open session</p>
    </div>
  );
}

function MetricTrendChart({
  metric,
  sessions,
}: {
  metric: MetricKey;
  sessions: TrendSession[];
}) {
  const navigate = useNavigate();
  const meta = METRIC_LABELS[metric];
  const points = buildPoints(sessions, metric);

  return (
    <div className="card">
      <div className="mb-2 flex items-baseline justify-between">
        <h3 className="text-sm font-semibold text-white">{meta.label}</h3>
        <span className="text-xs text-slate-500">{meta.unit}</span>
      </div>
      {points.length === 0 ? (
        <div className="flex h-48 items-center justify-center text-sm text-slate-500">
          No data for this metric
        </div>
      ) : (
        <div className="h-48 cursor-pointer">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={points}
              margin={{ top: 8, right: 12, left: 0, bottom: 0 }}
              onClick={(state) => {
                const point = state?.activePayload?.[0]?.payload as
                  | TrendPoint
                  | undefined;
                if (point?.sessionId) navigate(`/sessions/${point.sessionId}`);
              }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis
                dataKey="date"
                tickFormatter={formatDateTick}
                tick={{ fill: "#94a3b8", fontSize: 11 }}
                axisLine={{ stroke: "#475569" }}
                tickLine={{ stroke: "#475569" }}
              />
              <YAxis
                tick={{ fill: "#94a3b8", fontSize: 11 }}
                axisLine={{ stroke: "#475569" }}
                tickLine={{ stroke: "#475569" }}
                width={50}
                domain={["auto", "auto"]}
              />
              <Tooltip content={<TrendTooltip unit={meta.unit} />} />
              <Line
                type="monotone"
                dataKey="value"
                stroke={LINE_COLOR}
                strokeWidth={2}
                dot={renderTrendDot}
                activeDot={{ r: 5, fill: LINE_COLOR }}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}

export default function ProgressPage() {
  const { userId } = useParams<{ userId: string }>();
  const { user } = useAuth();

  const {
    data: trends,
    isLoading,
    error,
  } = useQuery({
    queryKey: ["trends", "history", userId ?? "me"],
    queryFn: () => getTrendsHistory(userId),
  });

  const sessions = trends?.sessions ?? [];
  const isViewingOther = !!userId && userId !== user?.id;
  const hasPreliminary = sessions.some(
    (s) => s.grading_mode === "local_degraded"
  );

  return (
    <div className="space-y-6">
      {/* Breadcrumb for instructor drill-down */}
      {isViewingOther && (
        <nav className="flex items-center gap-2 text-sm text-slate-400">
          <Link to="/trainees" className="hover:text-teal-400">
            Trainees
          </Link>
          <span>/</span>
          <span className="text-slate-200">{trends?.username ?? "..."}</span>
        </nav>
      )}

      {/* Page header */}
      <div>
        <h1 className="text-2xl font-bold text-white">
          {isViewingOther && trends
            ? `${trends.username}'s Progress`
            : "Progress"}
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Metric trends across graded sessions
        </p>
      </div>

      {isLoading ? (
        <div className="flex items-center justify-center py-24">
          <div className="h-6 w-6 animate-spin rounded-full border-2 border-slate-600 border-t-teal-500" />
        </div>
      ) : error ? (
        <div className="rounded-lg bg-red-400/10 px-4 py-3 text-sm text-red-400">
          Failed to load trend data.
        </div>
      ) : sessions.length === 0 ? (
        <div className="card py-16 text-center">
          <p className="text-sm text-slate-400">
            No graded sessions yet. Trends will appear here once sessions have
            been graded.
          </p>
        </div>
      ) : (
        <>
          {sessions.length < 2 && (
            <div className="rounded-lg bg-slate-700/30 px-4 py-3 text-sm text-slate-300">
              Only one graded session so far — trends will take shape after the
              next graded session.
            </div>
          )}

          {hasPreliminary && (
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <span
                className="inline-block h-3 w-3 rounded-full border-2"
                style={{ borderColor: LINE_COLOR, backgroundColor: HOLLOW_FILL }}
              />
              Hollow points are preliminary results graded locally in degraded
              mode; they may be replaced by final cloud results.
            </div>
          )}

          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {METRIC_KEYS.map((metric) => (
              <MetricTrendChart
                key={metric}
                metric={metric}
                sessions={sessions}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
}

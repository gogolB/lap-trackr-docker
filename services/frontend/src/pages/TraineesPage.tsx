import React from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
} from "recharts";
import {
  getUsers,
  getTrendsCohort,
  type CohortTrends,
} from "../api/client";
import { METRIC_KEYS, METRIC_LABELS, type MetricKey } from "../utils/metrics";
import { formatDate } from "../utils/format";

const BAR_COLOR = "#14b8a6"; // teal-500
const COHORT_LINE_COLOR = "#f59e0b"; // amber-500

function CohortMetricChart({
  metric,
  cohort,
}: {
  metric: MetricKey;
  cohort: CohortTrends;
}) {
  const meta = METRIC_LABELS[metric];
  const cohortMean = cohort.cohort_mean[metric];
  const data = cohort.users
    .filter((u) => u.mean[metric] !== null && u.mean[metric] !== undefined)
    .map((u) => ({
      name: u.username,
      value: u.mean[metric] as number,
    }));

  return (
    <div className="card">
      <div className="mb-2 flex items-baseline justify-between">
        <h3 className="text-sm font-semibold text-white">{meta.label}</h3>
        <span className="text-xs text-slate-500">
          mean per trainee, {meta.unit}
        </span>
      </div>
      {data.length === 0 ? (
        <div className="flex h-48 items-center justify-center text-sm text-slate-500">
          No data for this metric
        </div>
      ) : (
        <div className="h-48">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis
                dataKey="name"
                tick={{ fill: "#94a3b8", fontSize: 11 }}
                axisLine={{ stroke: "#475569" }}
                tickLine={{ stroke: "#475569" }}
                interval={0}
                angle={data.length > 5 ? -30 : 0}
                textAnchor={data.length > 5 ? "end" : "middle"}
                height={data.length > 5 ? 50 : 30}
              />
              <YAxis
                tick={{ fill: "#94a3b8", fontSize: 11 }}
                axisLine={{ stroke: "#475569" }}
                tickLine={{ stroke: "#475569" }}
                width={50}
              />
              <Tooltip
                cursor={{ fill: "#33415533" }}
                contentStyle={{
                  backgroundColor: "#1e293b",
                  border: "1px solid #334155",
                  borderRadius: "0.5rem",
                  color: "#f1f5f9",
                  fontSize: "0.875rem",
                }}
                formatter={(value: number) => [
                  `${value.toFixed(2)} ${meta.unit}`,
                  "Trainee mean",
                ]}
              />
              {cohortMean !== null && cohortMean !== undefined && (
                <ReferenceLine
                  y={cohortMean}
                  stroke={COHORT_LINE_COLOR}
                  strokeDasharray="6 3"
                  label={{
                    value: "cohort",
                    position: "insideTopRight",
                    fill: COHORT_LINE_COLOR,
                    fontSize: 11,
                  }}
                />
              )}
              <Bar dataKey="value" fill={BAR_COLOR} radius={[4, 4, 0, 0]} maxBarSize={48} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}

export default function TraineesPage() {
  const {
    data: users,
    isLoading: usersLoading,
    error: usersError,
  } = useQuery({
    queryKey: ["users"],
    queryFn: getUsers,
  });

  const {
    data: cohort,
    isLoading: cohortLoading,
    error: cohortError,
  } = useQuery({
    queryKey: ["trends", "cohort"],
    queryFn: getTrendsCohort,
  });

  return (
    <div className="space-y-6">
      {/* Page header */}
      <div>
        <h1 className="text-2xl font-bold text-white">Trainees</h1>
        <p className="mt-1 text-sm text-slate-400">
          Activity overview and cohort comparison
        </p>
      </div>

      {/* Trainee table */}
      <div className="card overflow-hidden p-0">
        {usersLoading ? (
          <div className="flex items-center justify-center py-16">
            <div className="h-6 w-6 animate-spin rounded-full border-2 border-slate-600 border-t-teal-500" />
          </div>
        ) : usersError ? (
          <div className="px-6 py-8">
            <div className="rounded-lg bg-red-400/10 px-4 py-3 text-sm text-red-400">
              Failed to load users.
            </div>
          </div>
        ) : !users || users.length === 0 ? (
          <div className="py-16 text-center text-sm text-slate-400">
            No users found.
          </div>
        ) : (
          <table className="w-full">
            <thead>
              <tr className="border-b border-slate-700/50 bg-slate-800/50">
                <th className="px-6 py-3.5 text-left text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Username
                </th>
                <th className="px-6 py-3.5 text-left text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Role
                </th>
                <th className="px-6 py-3.5 text-left text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Sessions
                </th>
                <th className="px-6 py-3.5 text-left text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Graded
                </th>
                <th className="px-6 py-3.5 text-left text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Last Activity
                </th>
                <th className="px-6 py-3.5 text-right text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Actions
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-700/30">
              {users.map((u) => (
                <tr key={u.id} className="transition-colors hover:bg-slate-700/20">
                  <td className="px-6 py-4">
                    <Link
                      to={`/trainees/${u.id}/progress`}
                      className="text-sm font-medium text-white hover:text-teal-400"
                    >
                      {u.username}
                    </Link>
                  </td>
                  <td className="px-6 py-4">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-medium ${
                        u.role === "instructor"
                          ? "bg-violet-400/10 text-violet-400"
                          : "bg-slate-700/50 text-slate-300"
                      }`}
                    >
                      {u.role}
                    </span>
                  </td>
                  <td className="px-6 py-4 font-mono text-sm text-slate-300">
                    {u.session_count}
                  </td>
                  <td className="px-6 py-4 font-mono text-sm text-slate-300">
                    {u.graded_count}
                  </td>
                  <td className="px-6 py-4 text-sm text-slate-300">
                    {u.last_session_at ? formatDate(u.last_session_at) : "—"}
                  </td>
                  <td className="px-6 py-4 text-right">
                    <Link
                      to={`/trainees/${u.id}/progress`}
                      className="text-sm font-medium text-teal-400 transition-colors hover:text-teal-300"
                    >
                      View Progress
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Cohort comparison */}
      <div className="space-y-4">
        <div className="flex items-baseline justify-between">
          <h2 className="text-lg font-semibold text-white">
            Cohort Comparison
          </h2>
          <span className="flex items-center gap-2 text-xs text-slate-400">
            <span
              className="inline-block h-0 w-6 border-t-2 border-dashed"
              style={{ borderColor: COHORT_LINE_COLOR }}
            />
            cohort mean
          </span>
        </div>

        {cohortLoading ? (
          <div className="card flex items-center justify-center py-16">
            <div className="h-6 w-6 animate-spin rounded-full border-2 border-slate-600 border-t-teal-500" />
          </div>
        ) : cohortError ? (
          <div className="rounded-lg bg-red-400/10 px-4 py-3 text-sm text-red-400">
            Failed to load cohort trends.
          </div>
        ) : !cohort || cohort.users.length === 0 ? (
          <div className="card py-16 text-center text-sm text-slate-400">
            No graded sessions in the cohort yet.
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {METRIC_KEYS.map((metric) => (
              <CohortMetricChart key={metric} metric={metric} cohort={cohort} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

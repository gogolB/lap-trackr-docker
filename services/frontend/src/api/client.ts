const BASE_URL = "";

function getToken(): string | null {
  return localStorage.getItem("lap_trackr_token");
}

function setToken(token: string): void {
  localStorage.setItem("lap_trackr_token", token);
}

function clearToken(): void {
  localStorage.removeItem("lap_trackr_token");
}

// ---- Auth failure handling ----
//
// Instead of hard-redirecting via window.location (which fires once per
// concurrent in-flight request, forces a full page reload, and loses the
// "from" location), the auth provider registers a handler here that clears
// auth state and navigates via react-router. The handler is idempotent, so
// concurrent 401s trigger exactly one navigation.

type AuthFailureHandler = () => void;

let authFailureHandler: AuthFailureHandler | null = null;

export function setAuthFailureHandler(fn: AuthFailureHandler | null): void {
  authFailureHandler = fn;
}

function handleUnauthorized(): never {
  if (authFailureHandler) {
    authFailureHandler();
  } else {
    // Fallback when no handler is registered (e.g., outside the app shell)
    clearToken();
  }
  throw new Error("Unauthorized");
}

async function request<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const token = getToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options.headers as Record<string, string>),
  };

  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 30000);
  try {
    const response = await fetch(`${BASE_URL}${path}`, {
      ...options,
      headers,
      signal: controller.signal,
    });

    if (response.status === 401) {
      handleUnauthorized();
    }

    if (!response.ok) {
      const errorBody = await response.text().catch(() => "");
      throw new Error(
        `API Error ${response.status}: ${errorBody || response.statusText}`
      );
    }

    if (response.status === 204) {
      return undefined as T;
    }

    // Some endpoints (e.g. 202 Accepted) may return an empty body.
    const text = await response.text();
    return text ? (JSON.parse(text) as T) : (undefined as T);
  } finally {
    clearTimeout(timeoutId);
  }
}

// ---- Auth ----

export interface LoginResponse {
  access_token: string;
  token_type: string;
}

export type UserRole = "trainee" | "instructor";

export interface User {
  id: string;
  username: string;
  role: UserRole;
  created_at: string;
}

export async function login(
  username: string,
  password: string
): Promise<LoginResponse> {
  const res = await request<LoginResponse>("/api/auth/login", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
  setToken(res.access_token);
  return res;
}

export async function register(
  username: string,
  password: string
): Promise<User> {
  return request<User>("/api/auth/register", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
}

export async function getMe(): Promise<User> {
  return request<User>("/api/auth/me");
}

// ---- Sessions ----

export type SessionStatus =
  | "recording"
  | "completed"
  | "exporting"
  | "export_failed"
  | "awaiting_init"
  | "grading"
  | "graded"
  | "failed";

export interface Session {
  id: string;
  user_id: string;
  name: string;
  status: SessionStatus;
  started_at: string;
  stopped_at: string | null;
  on_axis_path: string | null;
  off_axis_path: string | null;
  created_at: string;
  /** Present on instructor listings (e.g. GET /sessions?user_id=...) */
  owner_username?: string;
}

export interface SessionDetail extends Session {
  grading_result: GradingResult | null;
}

/** Compute duration in seconds from session timestamps */
export function getSessionDuration(session: Session): number | null {
  if (!session.started_at) return null;
  const start = new Date(session.started_at).getTime();
  const end = session.stopped_at
    ? new Date(session.stopped_at).getTime()
    : Date.now();
  return Math.floor((end - start) / 1000);
}

export async function getSessions(userId?: string): Promise<Session[]> {
  const qs = userId ? `?user_id=${encodeURIComponent(userId)}` : "";
  return request<Session[]>(`/api/sessions/${qs}`);
}

export async function getSession(id: string): Promise<SessionDetail> {
  return request<SessionDetail>(`/api/sessions/${id}`);
}

export async function startSession(name?: string): Promise<Session> {
  return request<Session>("/api/sessions/start", {
    method: "POST",
    body: JSON.stringify({ name: name || "" }),
  });
}

export async function stopSession(id: string): Promise<Session> {
  return request<Session>(`/api/sessions/${id}/stop`, {
    method: "POST",
  });
}

export async function deleteSession(id: string): Promise<void> {
  return request<void>(`/api/sessions/${id}`, {
    method: "DELETE",
  });
}

export interface JobProgress {
  session_id: string;
  status: string;
  stage: string | null;
  current: number;
  total: number;
  percent: number;
  detail: string;
  updated_at?: number | null;
  stage_started_at?: number | null;
  stages?: Record<
    string,
    {
      stage: string;
      current: number;
      total: number;
      percent: number;
      detail: string;
      status: string;
      updated_at: number;
      started_at: number;
    }
  >;
}

export async function getSessionProgress(id: string): Promise<JobProgress> {
  return request<JobProgress>(`/api/sessions/${id}/progress`);
}

/**
 * Fetch a protected binary resource with the Authorization header (never a
 * ?token= query param, which would leak the JWT into access logs, browser
 * history, and Referer headers) and return the response body as a Blob.
 */
export async function fetchAuthedBlob(path: string): Promise<Blob> {
  const token = getToken();
  if (!token) {
    throw new Error("Not authenticated");
  }

  const response = await fetch(`${BASE_URL}${path}`, {
    headers: { Authorization: `Bearer ${token}` },
  });

  if (response.status === 401) {
    handleUnauthorized();
  }

  if (!response.ok) {
    const errorBody = await response.text().catch(() => "");
    throw new Error(
      `API Error ${response.status}: ${errorBody || response.statusText}`
    );
  }

  return response.blob();
}

export interface DownloadUrl {
  url: string;
  expires_at: string;
}

/**
 * Hand a (short-lived, signed) URL to the browser as a plain anchor
 * navigation so the file streams straight to disk instead of buffering the
 * whole payload in memory as a Blob.
 */
function triggerBrowserDownload(url: string): void {
  const a = document.createElement("a");
  a.href = url;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

export async function downloadSession(id: string): Promise<void> {
  const { url } = await request<DownloadUrl>(`/api/sessions/${id}/download-url`);
  triggerBrowserDownload(url);
}

// ---- Session Artifacts ----

export interface SessionArtifact {
  filename: string;
  size_bytes: number;
  kind: string;
}

export type RegenerableArtifact = "classic_npz" | "full_mp4";

export async function getSessionArtifacts(
  id: string
): Promise<SessionArtifact[]> {
  return request<SessionArtifact[]>(`/api/sessions/${id}/artifacts`);
}

export async function downloadSessionArtifact(
  id: string,
  filename: string
): Promise<void> {
  const { url } = await request<DownloadUrl>(
    `/api/sessions/${id}/artifacts/${encodeURIComponent(filename)}/download-url`
  );
  triggerBrowserDownload(url);
}

/** Queue regeneration of a derived artifact (returns 202 Accepted). */
export async function regenerateArtifact(
  id: string,
  artifact: RegenerableArtifact
): Promise<void> {
  await request<unknown>(`/api/sessions/${id}/regenerate`, {
    method: "POST",
    body: JSON.stringify({ artifact }),
  });
}

// ---- Grading ----

export async function gradeSession(id: string): Promise<Session> {
  return request<Session>(`/api/sessions/${id}/grade`, {
    method: "POST",
  });
}

export async function retrySession(id: string): Promise<Session> {
  return request<Session>(`/api/sessions/${id}/retry`, {
    method: "POST",
  });
}

export async function reExportSession(id: string): Promise<Session> {
  return request<Session>(`/api/sessions/${id}/re-export`, {
    method: "POST",
  });
}

/** null = authoritative local / legacy result */
export type GradingMode = "cloud_full" | "local_degraded" | null;

export interface GradingResult {
  id: string;
  session_id: string;
  workspace_volume: number | null;
  avg_speed: number | null;
  max_jerk: number | null;
  path_length: number | null;
  economy_of_motion: number | null;
  total_time: number | null;
  grading_mode: GradingMode;
  completed_at: string | null;
  error: string | null;
  warnings: string[] | null;
}

export async function getResults(sessionId: string): Promise<GradingResult> {
  return request<GradingResult>(`/api/results/${sessionId}`);
}

export interface MetricsData {
  workspace_volume: number;
  avg_speed: number;
  max_jerk: number;
  path_length: number;
  economy_of_motion: number;
  total_time: number;
  per_instrument?: Record<
    string,
    {
      workspace_volume: number;
      avg_speed: number;
      max_jerk: number;
      path_length: number;
      economy_of_motion: number;
      total_time: number;
    }
  >;
}

export async function getMetrics(sessionId: string): Promise<MetricsData> {
  return request<MetricsData>(`/api/results/${sessionId}/metrics`);
}

export interface PoseData {
  frame_idx: number;
  timestamp: number;
  [key: string]: number | number[] | null;
}

export async function getPoses(sessionId: string): Promise<PoseData[]> {
  return request<PoseData[]>(`/api/results/${sessionId}/poses`);
}

// ---- ML Models ----

export type ModelStatus =
  | "available"
  | "downloading"
  | "ready"
  | "active"
  | "custom"
  | "failed";

export interface MLModel {
  id: string;
  slug: string;
  name: string;
  model_type: string;
  description: string | null;
  version: string | null;
  download_url: string | null;
  file_size_bytes: number | null;
  file_path: string | null;
  status: ModelStatus;
  is_active: boolean;
  is_custom: boolean;
  created_at: string;
  updated_at: string;
}

export interface ModelDownloadProgress {
  model_id: string;
  status: string;
  downloaded_bytes: number;
  total_bytes: number;
  percent: number;
  error: string | null;
}

export async function getModels(): Promise<MLModel[]> {
  return request<MLModel[]>("/api/models/");
}

export async function downloadModel(id: string): Promise<MLModel> {
  return request<MLModel>(`/api/models/${id}/download`, { method: "POST" });
}

export async function getModelProgress(
  id: string
): Promise<ModelDownloadProgress> {
  return request<ModelDownloadProgress>(`/api/models/${id}/progress`);
}

export async function activateModel(id: string): Promise<MLModel> {
  return request<MLModel>(`/api/models/${id}/activate`, { method: "POST" });
}

export async function deleteModel(id: string): Promise<void> {
  return request<void>(`/api/models/${id}`, { method: "DELETE" });
}

export async function uploadModel(file: File): Promise<MLModel> {
  const token = getToken();
  const formData = new FormData();
  formData.append("file", file);

  const headers: Record<string, string> = {};
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  const response = await fetch(`${BASE_URL}/api/models/upload`, {
    method: "POST",
    headers,
    body: formData,
  });

  if (!response.ok) {
    const errorBody = await response.text().catch(() => "");
    throw new Error(
      `API Error ${response.status}: ${errorBody || response.statusText}`
    );
  }

  return response.json();
}

// ---- Calibration ----

export interface BoardConfig {
  rows: number;
  cols: number;
  square_size_mm: number;
  marker_size_mm: number;
  aruco_dict: string;
}

export interface CalibrationCaptureResult {
  success: boolean;
  markers_detected: number;
  charuco_corners: number;
  coverage_pct: number;
  total_captures: number;
  preview_jpeg_b64: string | null;
}

export interface CalibrationStatus {
  [camera: string]: {
    total_captures: number;
    board_config: BoardConfig;
  };
}

export interface CalibrationData {
  version: number;
  is_global: boolean;
  camera_name: string;
  intrinsics: {
    fx: number;
    fy: number;
    cx: number;
    cy: number;
    distortion: number[];
    image_width: number;
    image_height: number;
  };
  extrinsic_matrix: number[][] | null;
  board_config: BoardConfig;
  quality: {
    reprojection_error: number;
    num_frames_used: number;
  };
}

export interface CalibrationDefault {
  id: string;
  camera_name: string;
  is_default: boolean;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  image_width: number;
  image_height: number;
  reprojection_error: number | null;
  num_frames_used: number | null;
  created_at: string;
}

export async function captureCalibrationFrame(
  camera: string
): Promise<CalibrationCaptureResult> {
  return request<CalibrationCaptureResult>(
    `/api/calibration/capture/${camera}`,
    { method: "POST" }
  );
}

export async function computeCalibration(
  camera: string,
  saveAsDefault: boolean = true
): Promise<CalibrationData> {
  return request<CalibrationData>(
    `/api/calibration/compute/${camera}?save_as_default=${saveAsDefault}`,
    { method: "POST" }
  );
}

export async function resetCalibration(
  camera: string
): Promise<{ status: string }> {
  return request<{ status: string }>(
    `/api/calibration/reset/${camera}`,
    { method: "POST" }
  );
}

export async function getCalibrationStatus(): Promise<CalibrationStatus> {
  return request<CalibrationStatus>("/api/calibration/status");
}

export async function getDefaultCalibrations(): Promise<CalibrationDefault[]> {
  return request<CalibrationDefault[]>("/api/calibration/defaults");
}

export async function deleteDefaultCalibration(
  camera: string
): Promise<void> {
  return request<void>(`/api/calibration/defaults/${camera}`, {
    method: "DELETE",
  });
}

// ---- Stereo Calibration ----

export interface StereoCaptureResult {
  on_axis: CalibrationCaptureResult;
  off_axis: CalibrationCaptureResult;
}

export interface StereoCalibrationResult {
  on_axis: CalibrationData;
  off_axis: CalibrationData;
  stereo: {
    T_on_to_off: number[][];
    on_axis_reprojection_error: number;
    off_axis_reprojection_error: number;
  };
}

export async function captureStereoCalibrationFrame(): Promise<StereoCaptureResult> {
  return request<StereoCaptureResult>("/api/calibration/capture/stereo", {
    method: "POST",
  });
}

export async function computeStereoCalibration(
  saveAsDefault: boolean = true
): Promise<StereoCalibrationResult> {
  return request<StereoCalibrationResult>(
    `/api/calibration/compute/stereo?save_as_default=${saveAsDefault}`,
    { method: "POST" }
  );
}

export async function resetStereoCalibration(): Promise<{ status: string }> {
  return request<{ status: string }>("/api/calibration/reset/stereo", {
    method: "POST",
  });
}

// ---- Tip Initialization ----

export interface TipDetection {
  label: string;
  x: number;
  y: number;
  confidence: number;
  color: string;
}

export interface TipInitData {
  detections: Record<string, TipDetection[]>;
  sample_frames: string[];
}

export async function getTipInit(id: string): Promise<TipInitData> {
  return request<TipInitData>(`/api/sessions/${id}/tip-init`);
}

export async function updateTipInit(
  id: string,
  tips: Record<string, TipDetection[]>
): Promise<{ status: string }> {
  return request<{ status: string }>(`/api/sessions/${id}/tip-init`, {
    method: "PUT",
    body: JSON.stringify({ tips }),
  });
}

/**
 * Path to a session sample frame. This endpoint requires authentication —
 * fetch it with the Authorization header (see useAuthedImage) rather than
 * embedding a ?token= query param in the URL.
 */
export function getSampleFrameUrl(id: string, filename: string): string {
  return `${BASE_URL}/api/sessions/${id}/sample-frame/${encodeURIComponent(filename)}`;
}

// ---- Users (instructor) ----

export interface UserSummary {
  id: string;
  username: string;
  role: UserRole;
  created_at: string;
  session_count: number;
  graded_count: number;
  last_session_at: string | null;
}

export async function getUsers(): Promise<UserSummary[]> {
  return request<UserSummary[]>("/api/users");
}

// ---- Trends ----

export interface TrendMetrics {
  workspace_volume: number | null;
  avg_speed: number | null;
  max_jerk: number | null;
  path_length: number | null;
  economy_of_motion: number | null;
  total_time: number | null;
}

export interface TrendSession {
  session_id: string;
  name: string;
  started_at: string;
  grading_mode: GradingMode;
  metrics: TrendMetrics;
}

export interface TrendsHistory {
  user_id: string;
  username: string;
  /** Graded sessions only, chronological ascending */
  sessions: TrendSession[];
}

export async function getTrendsHistory(
  userId?: string
): Promise<TrendsHistory> {
  const qs = userId ? `?user_id=${encodeURIComponent(userId)}` : "";
  return request<TrendsHistory>(`/api/trends/history${qs}`);
}

export interface CohortUserTrend {
  user_id: string;
  username: string;
  session_count: number;
  latest: TrendMetrics;
  mean: TrendMetrics;
}

export interface CohortTrends {
  users: CohortUserTrend[];
  cohort_mean: TrendMetrics;
}

export async function getTrendsCohort(): Promise<CohortTrends> {
  return request<CohortTrends>("/api/trends/cohort");
}

// ---- System Disk ----

export interface DiskUsage {
  total_bytes: number;
  used_bytes: number;
  free_bytes: number;
  session_count: number;
}

export async function getDiskUsage(): Promise<DiskUsage> {
  return request<DiskUsage>("/api/system/disk");
}

// ---- System Health ----

export interface ServiceHealth {
  status: "ok" | "error";
  latency_ms?: number;
  error?: string;
  [key: string]: unknown;
}

export interface SystemHealth {
  overall: "healthy" | "degraded";
  services: {
    api: ServiceHealth;
    database: ServiceHealth;
    redis: ServiceHealth;
    camera: ServiceHealth;
    grader: ServiceHealth;
  };
}

export async function getSystemHealth(): Promise<SystemHealth> {
  return request<SystemHealth>("/api/health/system");
}

// ---- Camera Config ----

export interface CameraConfig {
  on_axis_serial: string;
  off_axis_serial: string;
  on_axis_swap_eyes: boolean;
  off_axis_swap_eyes: boolean;
  on_axis_rotation: number;
  off_axis_rotation: number;
  on_axis_flip_h: boolean;
  on_axis_flip_v: boolean;
  off_axis_flip_h: boolean;
  off_axis_flip_v: boolean;
  camera_fps: number;
  on_axis_whitebalance_auto: boolean;
  off_axis_whitebalance_auto: boolean;
  on_axis_whitebalance_temperature: number;
  off_axis_whitebalance_temperature: number;
  updated_at: string | null;
}

export interface CameraConfigUpdate {
  on_axis_serial?: string;
  off_axis_serial?: string;
  on_axis_swap_eyes?: boolean;
  off_axis_swap_eyes?: boolean;
  on_axis_rotation?: number;
  off_axis_rotation?: number;
  on_axis_flip_h?: boolean;
  on_axis_flip_v?: boolean;
  off_axis_flip_h?: boolean;
  off_axis_flip_v?: boolean;
  camera_fps?: number;
  on_axis_whitebalance_auto?: boolean;
  off_axis_whitebalance_auto?: boolean;
  on_axis_whitebalance_temperature?: number;
  off_axis_whitebalance_temperature?: number;
}

export async function getCameraConfig(): Promise<CameraConfig> {
  return request<CameraConfig>("/api/camera-config/");
}

export async function updateCameraConfig(
  data: CameraConfigUpdate
): Promise<CameraConfig> {
  return request<CameraConfig>("/api/camera-config/", {
    method: "PUT",
    body: JSON.stringify(data),
  });
}

export async function applyCameraConfig(): Promise<{ status: string }> {
  return request<{ status: string }>("/api/camera-config/apply", {
    method: "POST",
  });
}

// ---- Token utilities exposed for auth hook ----

export { getToken, setToken, clearToken };

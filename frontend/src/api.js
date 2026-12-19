const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "/api";
const MEDIA_BASE_URL = import.meta.env.VITE_MEDIA_BASE_URL || "";
const ACCESS_TOKEN_KEY = "facefinder_access_token";
const REFRESH_TOKEN_KEY = "facefinder_refresh_token";
const DEBUG_LOGS = import.meta.env.DEV || import.meta.env.VITE_DEBUG_LOGS === "true";
let refreshPromise = null;

export function mediaUrl(value) {
  if (!value) return "";
  try {
    const apiUrl = new URL(API_BASE_URL, window.location.origin);
    const devMediaUrl = new URL(window.location.origin);
    devMediaUrl.port = "7777";
    const mediaOrigin = MEDIA_BASE_URL
      ? new URL(MEDIA_BASE_URL, window.location.origin).origin
      : import.meta.env.DEV && API_BASE_URL.startsWith("/")
        ? devMediaUrl.origin
        : apiUrl.origin;
    return new URL(value, `${mediaOrigin}/`).toString();
  } catch {
    return value;
  }
}

export function apiUrl(path) {
  return `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
}

function debugLog(level, message, details = {}) {
  if (!DEBUG_LOGS) return;
  console[level](`[FaceFinder] ${message}`, details);
}

function tokenData(data) {
  return data?.tokens || data || {};
}

export function storeTokens(data) {
  const tokens = tokenData(data);
  if (tokens.access_token && tokens.refresh_token) {
    localStorage.setItem(ACCESS_TOKEN_KEY, tokens.access_token);
    localStorage.setItem(REFRESH_TOKEN_KEY, tokens.refresh_token);
  }
}

export function clearTokens() {
  localStorage.removeItem(ACCESS_TOKEN_KEY);
  localStorage.removeItem(REFRESH_TOKEN_KEY);
}

function accessToken() {
  return localStorage.getItem(ACCESS_TOKEN_KEY) || "";
}

function refreshToken() {
  return localStorage.getItem(REFRESH_TOKEN_KEY) || "";
}

export function getRefreshToken() {
  return refreshToken();
}

async function responseData(response) {
  const type = response.headers.get("content-type") || "";
  return type.includes("application/json") ? response.json() : {};
}

async function refreshAccessToken() {
  if (refreshPromise) {
    debugLog("debug", "token_refresh_joined_existing_request");
    return refreshPromise;
  }

  const currentRefreshToken = refreshToken();
  if (!currentRefreshToken) {
    const error = new Error("Session expired.");
    error.sessionExpired = true;
    throw error;
  }
  refreshPromise = (async () => {
    debugLog("debug", "token_refresh_started");
    const response = await fetch(`${API_BASE_URL}/auth/refresh/`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: currentRefreshToken }),
      credentials: "include",
    });
    const data = await responseData(response);
    if (!response.ok) {
      debugLog("warn", "token_refresh_failed", { status: response.status });
      const error = new Error(data.detail || "Unable to refresh the session.");
      error.sessionExpired = response.status === 401;
      throw error;
    }
    storeTokens(data);
    debugLog("debug", "token_refresh_succeeded");
    return accessToken();
  })();

  try {
    return await refreshPromise;
  } finally {
    refreshPromise = null;
  }
}

export async function apiRequest(path, options = {}, canRefresh = true) {
  const method = (options.method || "GET").toUpperCase();
  debugLog("debug", "api_request_started", { method, path });
  const isFormData = typeof FormData !== "undefined" && options.body instanceof FormData;
  const headers = { ...(!isFormData && !["GET", "HEAD", "OPTIONS"].includes(method) ? { "Content-Type": "application/json" } : {}), ...(options.headers || {}) };
  const currentAccessToken = accessToken();
  const isPublicAuthRequest = path.startsWith("/auth/login/") || path.startsWith("/auth/refresh/") || path === "/companies/";
  const isPublicVerificationRequest = path.startsWith("/backend/verification_session/") || path.startsWith("/backend/get_transaction_information/") || path.startsWith("/backend/verification/");
  const isPublicRequest = isPublicAuthRequest || isPublicVerificationRequest;
  if (currentAccessToken && !headers.Authorization && !isPublicRequest) headers.Authorization = `Bearer ${currentAccessToken}`;
  const response = await fetch(`${API_BASE_URL}${path}`, { ...options, method, credentials: "include", headers });
  const data = await responseData(response);
  debugLog(response.ok ? "debug" : "warn", "api_request_completed", { method, path, status: response.status });

  if (response.status === 401 && canRefresh && !isPublicRequest) {
    try {
      const latestAccessToken = accessToken();
      const newAccessToken = latestAccessToken && latestAccessToken !== currentAccessToken
        ? latestAccessToken
        : await refreshAccessToken();
      return apiRequest(path, { ...options, headers: { ...(options.headers || {}), Authorization: `Bearer ${newAccessToken}` } }, false);
    } catch (refreshError) {
      debugLog("warn", "session_refresh_failed", { path });
      if (refreshError.sessionExpired) clearTokens();
      throw new Error(refreshError.message || "Session expired. Please sign in again.");
    }
  }

  if (!response.ok) throw new Error(data.detail || "Unable to complete request");
  storeTokens(data);
  return data;
}

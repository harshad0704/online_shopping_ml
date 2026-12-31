import axios from 'axios'

// Read API base URL from build-time env var.
// Localhost fallback is scoped to dev mode ONLY so production bundles never embed a hardcoded localhost URL.
const rawBaseUrl = import.meta.env.VITE_API_BASE_URL || (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '')
const API_BASE_URL = rawBaseUrl.replace(/\/+$/, '')

if (!API_BASE_URL && import.meta.env.PROD) {
  console.error('VITE_API_BASE_URL is not configured for this production build.')
}

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 20000,
  headers: {
    'Content-Type': 'application/json',
  },
})

/**
 * Convert Axios errors into clean, user-friendly messages without leaking
 * internal server traces, host paths, or raw exception dumps.
 */
export function parseApiError(error, fallbackMessage = 'Unable to reach the prediction API.') {
  if (!error) return fallbackMessage

  if (error.response) {
    const { status, data } = error.response

    if (status === 422 && Array.isArray(data?.detail)) {
      const formatted = data.detail.map((item) => {
        const field = Array.isArray(item.loc) ? item.loc.slice(1).join('.') : 'input'
        return field ? `${field}: ${item.msg}` : item.msg
      })
      return {
        status,
        title: 'Validation Error (HTTP 422)',
        message: 'One or more submitted session features are invalid.',
        details: formatted,
      }
    }

    if (status === 503) {
      return {
        status,
        title: 'Service Unavailable (HTTP 503)',
        message: typeof data?.detail === 'string'
          ? data.detail
          : 'Required model artifacts or explainability components are currently unavailable.',
        details: [],
      }
    }

    if (status >= 500) {
      return {
        status,
        title: `Server Error (HTTP ${status})`,
        message: 'An unexpected error occurred on the backend server. Please try again.',
        details: [],
      }
    }

    return {
      status,
      title: `Request Error (HTTP ${status})`,
      message: typeof data?.detail === 'string' ? data.detail : fallbackMessage,
      details: [],
    }
  }

  if (error.code === 'ECONNABORTED') {
    return {
      status: 0,
      title: 'Request Timed Out',
      message: 'The backend took too long to respond. Verify the FastAPI server is running.',
      details: [],
    }
  }

  return {
    status: 0,
    title: 'Backend Unreachable',
    message: `Could not connect to the FastAPI server at ${API_BASE_URL}. Make sure it is running and CORS allows this origin.`,
    details: [],
  }
}

export async function fetchHealth() {
  try {
    const { data } = await apiClient.get('/health')
    return data
  } catch (error) {
    // /health legitimately returns HTTP 503 with a structured degraded payload
    if (error.response?.status === 503 && error.response?.data?.status) {
      return error.response.data
    }
    throw error
  }
}

export async function fetchStats() {
  const { data } = await apiClient.get('/api/stats')
  return data
}

export async function fetchMetrics() {
  const { data } = await apiClient.get('/api/metrics')
  return data
}

export async function predictPurchase(sessionPayload) {
  const { data } = await apiClient.post('/api/predict', sessionPayload)
  return data
}

export async function explainPrediction(sessionPayload) {
  const { data } = await apiClient.post('/api/explain', sessionPayload)
  return data
}

export { API_BASE_URL }

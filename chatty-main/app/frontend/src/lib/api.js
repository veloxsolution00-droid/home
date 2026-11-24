const API_ROOT = (import.meta.env.VITE_API_BASE || '/api').replace(/\/$/, '')

// Ensure loopback only to maintain 100% private offline execution
if (/^https?:\/\//i.test(API_ROOT)) {
  const parsed = new URL(API_ROOT)
  const allowed = ['localhost', '127.0.0.1', '[::1]']
  if (!allowed.includes(parsed.hostname)) {
    throw new Error('DOC AI is offline-only. VITE_API_BASE must use a loopback address.')
  }
}

async function request(path, options = {}, timeoutMs = 60000) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(new Error('Request timed out')), timeoutMs)

  // Link caller signal if provided for immediate cancellation (Stop generation)
  if (options.signal) {
    if (options.signal.aborted) {
      clearTimeout(timer)
      throw new DOMException('Aborted', 'AbortError')
    }
    options.signal.addEventListener('abort', () => controller.abort(options.signal.reason), { once: true })
  }

  try {
    const response = await fetch(`${API_ROOT}${path}`, {
      ...options,
      signal: controller.signal,
    })
    const body = await response.json().catch(() => ({}))
    if (!response.ok) {
      throw new Error(body.detail || body.message || `API error ${response.status}`)
    }
    return body
  } finally {
    clearTimeout(timer)
  }
}

export const api = {
  get: (path, timeout = 30000, signal = null) =>
    request(path, { method: 'GET', signal }, timeout),
  post: (path, body, timeout = 30000, signal = null) =>
    request(
      path,
      {
        method: 'POST',
        headers: body instanceof FormData ? {} : { 'Content-Type': 'application/json' },
        body: body instanceof FormData ? body : JSON.stringify(body ?? {}),
        signal,
      },
      timeout
    ),
  delete: (path, timeout = 30000, signal = null) =>
    request(path, { method: 'DELETE', signal }, timeout),
  upload: (files, signal = null) => {
    const form = new FormData()
    files.forEach(file => form.append('files', file, file.name))
    return request('/documents/upload', { method: 'POST', body: form, signal }, 600000)
  },
}

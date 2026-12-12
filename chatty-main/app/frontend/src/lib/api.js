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

// POST to a server-sent-events endpoint. Calls onEvent(name, data) for every
// event and resolves with the payload of the final `result` event; an `error`
// event rejects with its detail. Progress events carry stage names only, never
// unverified answer text.
async function stream(path, body, onEvent, timeoutMs = 600000, signal = null) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(new Error('Request timed out')), timeoutMs)
  if (signal) {
    if (signal.aborted) {
      clearTimeout(timer)
      throw new DOMException('Aborted', 'AbortError')
    }
    signal.addEventListener('abort', () => controller.abort(signal.reason), { once: true })
  }
  try {
    const response = await fetch(`${API_ROOT}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(body ?? {}),
      signal: controller.signal,
    })
    if (!response.ok || !response.body) {
      const errBody = await response.json().catch(() => ({}))
      const error = new Error(errBody.detail || errBody.message || `API error ${response.status}`)
      error.status = response.status
      throw error
    }
    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let result = null
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n')
      let boundary
      while ((boundary = buffer.indexOf('\n\n')) !== -1) {
        const block = buffer.slice(0, boundary)
        buffer = buffer.slice(boundary + 2)
        let name = 'message'
        const dataLines = []
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) name = line.slice(6).trim()
          else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart())
        }
        if (!dataLines.length) continue
        let data
        try { data = JSON.parse(dataLines.join('\n')) } catch { continue }
        if (name === 'error') {
          const error = new Error(data.detail || 'The answer pipeline failed.')
          error.status = data.status_code
          throw error
        }
        if (name === 'result') result = data
        else if (onEvent) onEvent(name, data)
      }
    }
    if (!result) throw new Error('The answer stream ended without a result.')
    return result
  } finally {
    clearTimeout(timer)
  }
}

export const api = {
  stream,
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

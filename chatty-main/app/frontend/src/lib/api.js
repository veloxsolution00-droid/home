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
  async streamPost(path, body, { onStatus, onToken, timeoutMs = 600000, signal = null } = {}) {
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
        throw new Error(errBody.detail || errBody.message || `API error ${response.status}`)
      }
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let finalResult = null
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const frames = buffer.split('\n\n')
        buffer = frames.pop() || ''
        for (const frame of frames) {
          let eventName = 'message'
          let dataLine = ''
          for (const line of frame.split('\n')) {
            if (line.startsWith('event:')) eventName = line.slice(6).trim()
            else if (line.startsWith('data:')) dataLine += line.slice(5).trim()
          }
          if (!dataLine) continue
          const payload = JSON.parse(dataLine)
          if (eventName === 'status' && onStatus) onStatus(payload.stage)
          else if (eventName === 'token' && onToken) onToken(payload.delta || '')
          else if (eventName === 'done') finalResult = payload
          else if (eventName === 'error') throw new Error(payload.detail || 'Streaming failed')
        }
      }
      if (!finalResult) throw new Error('Stream ended before a final response was received.')
      return finalResult
    } finally {
      clearTimeout(timer)
    }
  },
}

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { Check, AlertCircle, CircleHelp, X } from 'lucide-react'
import TopBar from './components/TopBar.jsx'
import Sidebar from './components/Sidebar.jsx'
import ChatWorkspace from './components/ChatWorkspace.jsx'
import DocumentLibrary from './components/DocumentLibrary.jsx'
import ProcessingQueue from './components/ProcessingQueue.jsx'
import BackgroundScene from './components/BackgroundScene.jsx'
import { api } from './lib/api.js'

const newId = () => (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
  ? crypto.randomUUID().replaceAll('-', '')
  : `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}${Math.random().toString(36).slice(2, 10)}`)
const isIndexed = d => d.processing_status === 'indexed' && (d.indexing_status || 'complete') === 'complete'

export default function App() {
  const [theme, setTheme] = useState(
    () => localStorage.getItem('doc_ai_theme_v3') || 'dark'
  )
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false)
  const [mobileNav, setMobileNav] = useState(false)
  const [page, setPage] = useState('chat')

  // Backend state
  const [health, setHealth] = useState(null)
  const [healthError, setHealthError] = useState('')
  const [documents, setDocuments] = useState([])
  const [jobs, setJobs] = useState([])
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [notice, setNotice] = useState(null)

  // Scope
  const [scopeMode, setScopeMode] = useState('collection')
  const [selectedIds, setSelectedIds] = useState([])

  // Session state & isolation
  const [sessionId, setSessionId] = useState(newId)
  const [sessions, setSessions] = useState([])
  const [sessionMessages, setSessionMessages] = useState({})
  const [inFlightMap, setInFlightMap] = useState({}) // sessionId -> { controller, question }
  const inFlightRef = useRef({})

  const [question, setQuestion] = useState('')
  const fileInputRef = useRef(null)

  // Synchronize theme to document body
  useEffect(() => {
    localStorage.setItem('doc_ai_theme_v3', theme)
    localStorage.setItem('doc_ai_theme', theme)
    document.documentElement.className = theme === 'dark' ? 'theme-dark' : 'theme-light'
  }, [theme])

  // Initial and periodic data refresh
  const refresh = useCallback(async (quiet = false) => {
    if (!quiet) setLoading(true)
    try {
      const [h, d, j] = await Promise.all([
        api.get('/health', 8000),
        api.get('/documents', 12000),
        api.get('/jobs', 12000),
      ])
      setHealth(h)
      setHealthError('')
      setDocuments(d.documents || [])
      setJobs(j.jobs || [])
    } catch (e) {
      setHealthError(e.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refresh()
    const timer = setInterval(() => refresh(true), 4000)
    return () => clearInterval(timer)
  }, [refresh])

  // Load available sessions list
  useEffect(() => {
    api.get('/chat/sessions', 10000)
      .then(r => setSessions(r.sessions || []))
      .catch(() => {})
  }, [documents.length])

  // Filter indexed documents
  const indexedDocs = useMemo(() => documents.filter(isIndexed), [documents])
  const activeIds = useMemo(() => {
    if (scopeMode === 'collection' || scopeMode === 'auto' || scopeMode === 'general') return []
    return selectedIds.filter(id => indexedDocs.some(d => d.document_id === id)).sort()
  }, [scopeMode, selectedIds, indexedDocs])

  const canAsk =
    scopeMode === 'auto' ||
    scopeMode === 'general' ||
    (indexedDocs.length > 0 &&
      (scopeMode === 'collection' ||
        (scopeMode === 'selected' && activeIds.length > 0) ||
        (scopeMode === 'compare' && activeIds.length >= 2)))

  const activeJobs = useMemo(
    () =>
      jobs.filter(j =>
        ['queued', 'processing', 'cancel_requested', 'failed', 'cancelled', 'delete_failed'].includes(j.status)
      ),
    [jobs]
  )

  const indexedChunks = useMemo(
    () => indexedDocs.reduce((sum, d) => sum + Number(d.chunk_count || 0), 0),
    [indexedDocs]
  )

  // Default selection to first indexed doc if none selected
  useEffect(() => {
    if (indexedDocs.length > 0 && selectedIds.length === 0 && scopeMode !== 'collection') {
      setSelectedIds([indexedDocs[0].document_id])
    }
  }, [indexedDocs, selectedIds.length, scopeMode])

  // Keyboard shortcut: Cmd/Ctrl + K for new conversation
  useEffect(() => {
    const onKey = e => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        startNewChat()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const notify = (type, text) => {
    setNotice({ type, text })
    window.setTimeout(() => setNotice(null), 5000)
  }

  const startNewChat = () => {
    const nextId = newId()
    setSessionId(nextId)
    setSessionMessages(prev => ({ ...prev, [nextId]: [] }))
    setQuestion('')
    setPage('chat')
  }

  const loadSession = async id => {
    setSessionId(id)
    setPage('chat')

    // If session messages already in local cache, use them immediately
    if (sessionMessages[id]) return

    try {
      const data = await api.get(`/chat/sessions/${encodeURIComponent(id)}`)
      setSessionMessages(prev => ({
        ...prev,
        [id]: (data.messages || []).map(m => ({ ...m, data: m.data || m })),
      }))
    } catch (e) {
      notify('error', `Could not load conversation: ${e.message}`)
    }
  }

  const deleteSession = async (id, e) => {
    if (e) e.stopPropagation()
    if (!window.confirm('Delete this conversation history?')) return
    try {
      try {
        await api.delete(`/chat/sessions/${encodeURIComponent(id)}`, 10000)
      } catch (err) {
        console.debug('Session remote delete skipped or not found:', err)
      }
      setSessions(prev => prev.filter(s => s.session_id !== id))
      setSessionMessages(prev => {
        const next = { ...prev }
        delete next[id]
        return next
      })
      if (sessionId === id) startNewChat()
      notify('success', 'Conversation deleted.')
    } catch (err) {
      notify('error', `Could not delete conversation: ${err.message}`)
    }
  }

  const clearAllSessions = async () => {
    if (!sessions.length) return
    if (!window.confirm(`Delete all ${sessions.length} conversation histories?`)) return
    try {
      await Promise.all(
        sessions.map(s => api.delete(`/chat/sessions/${encodeURIComponent(s.session_id)}`, 10000).catch(() => {}))
      )
      setSessions([])
      setSessionMessages({})
      startNewChat()
      notify('success', 'All conversation histories deleted.')
    } catch (e) {
      notify('error', `Failed to delete history: ${e.message}`)
    }
  }

  const deleteDoc = async id => {
    if (!window.confirm('Delete this document from the local library?')) return
    try {
      await api.delete(`/documents/${encodeURIComponent(id)}`, 30000)
      notify('success', 'Document deleted.')
      await refresh(true)
    } catch (e) {
      notify('error', `Delete failed: ${e.message}`)
    }
  }

  const jobAction = async (job, action) => {
    try {
      if (action === 'delete') {
        if (!window.confirm(`Delete job for "${job.filename || 'file'}"?`)) return
        await api.delete(`/jobs/${encodeURIComponent(job.job_id)}/delete`, 30000)
        notify('success', 'Job deleted from queue.')
      } else {
        await api.post(`/jobs/${encodeURIComponent(job.job_id)}/${action}`, {})
        notify('success', action === 'cancel' ? 'Cancellation requested.' : 'Retry requested.')
      }
      await refresh(true)
    } catch (e) {
      notify('error', e.message)
    }
  }

  const addFiles = async files => {
    if (!files?.length) return
    const maxBatch = Number(health?.limits?.max_batch_mb || 500)
    const total = files.reduce((n, f) => n + f.size, 0)
    if (total > maxBatch * 1048576) {
      return notify('error', `Selected files exceed the ${maxBatch} MB batch limit.`)
    }
    setUploading(true)
    try {
      const result = await api.upload(files)
      notify('success', `Accepted ${result.files} file(s) · Processing queued.`)
      await refresh(true)
      setPage('queue')
    } catch (e) {
      notify('error', `Upload failed: ${e.message}`)
    } finally {
      setUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  // Send Query with Strict Session Isolation & AbortSignal support
  const ask = async () => {
    const q = question.trim()
    const targetSessionId = sessionId
    if (!q || !canAsk || inFlightRef.current[targetSessionId]) return

    const userMessage = { role: 'user', content: q }
    const priorMessages = sessionMessages[targetSessionId] || []
    const updatedMessages = [...priorMessages, userMessage]

    // 1. Immediately store user message for this specific session
    setSessionMessages(prev => ({
      ...prev,
      [targetSessionId]: updatedMessages,
    }))
    setQuestion('')

    // 2. Immediately create/update chat history in sidebar so it appears in the list instantly
    setSessions(prev => {
      const idx = prev.findIndex(s => s.session_id === targetSessionId)
      if (idx !== -1) {
        const updated = [...prev]
        updated[idx] = { ...updated[idx], last_message: q, updated_at: new Date().toISOString() }
        return updated
      }
      return [
        {
          session_id: targetSessionId,
          last_message: q,
          created_at: new Date().toISOString(),
          message_count: 1,
        },
        ...prev,
      ]
    })

    // 3. Set up AbortController and track in-flight query for targetSessionId
    const controller = new AbortController()
    inFlightRef.current[targetSessionId] = controller
    setInFlightMap(prev => ({
      ...prev,
      [targetSessionId]: { controller, question: q },
    }))

    const history = priorMessages
      .slice(-8)
      .filter(m => ['user', 'assistant'].includes(m.role) && m.content?.trim())
      .map(m => ({
        role: m.role,
        content: String(m.content).slice(0, 2000),
        scope_fingerprint: m.scope_fingerprint,
        source_mode: m.data?.source_mode || m.source_mode,
        sources: Array.isArray(m.data?.sources)
          ? m.data.sources.slice(0, 4).map(s => ({
              document_id: s.document_id,
              filename: s.filename,
            }))
          : undefined,
      }))

    const streamMsgId = newId()
    let streamedText = ''
    setSessionMessages(prev => ({
      ...prev,
      [targetSessionId]: [
        ...(prev[targetSessionId] || []),
        { id: streamMsgId, role: 'assistant', content: '', streaming: true },
      ],
    }))

    try {
      const result = await api.streamPost(
        '/chat/stream',
        {
          question: q,
          history,
          session_id: targetSessionId,
          scope_mode: scopeMode,
          document_ids: activeIds,
        },
        {
          timeoutMs: 600000,
          signal: controller.signal,
          onStatus: stage => {
            if (streamedText) return
            const label =
              stage === 'retrieving'
                ? 'Searching documents…'
                : stage === 'generating'
                ? 'Generating answer…'
                : stage === 'validating'
                ? 'Checking citations…'
                : ''
            if (!label) return
            setSessionMessages(prev => ({
              ...prev,
              [targetSessionId]: (prev[targetSessionId] || []).map(m =>
                m.id === streamMsgId && !streamedText ? { ...m, content: label } : m
              ),
            }))
          },
          onToken: delta => {
            streamedText += delta
            setSessionMessages(prev => ({
              ...prev,
              [targetSessionId]: (prev[targetSessionId] || []).map(m =>
                m.id === streamMsgId ? { ...m, content: streamedText } : m
              ),
            }))
          },
        }
      )

      // 3. Finalize streamed placeholder with the verified response payload
      const isAmbiguous = result.status === 'ambiguous' || result.answerability === 'ambiguous'
      const assistantContent = isAmbiguous
        ? (result.clarification_question || result.answer || 'Could you please clarify your question?')
        : (result.answer || 'No answer returned.')
      const memoryCleared = Boolean(result.memory_cleared)
      const memoryNotice = result.memory_notice || (memoryCleared ? 'The previous memory has been cleared.' : null)
      if (memoryCleared && memoryNotice) {
        notify('info', memoryNotice)
      }
      const assistantMessage = {
        id: streamMsgId,
        role: 'assistant',
        content: assistantContent,
        memory_cleared: memoryCleared,
        memory_notice: memoryNotice,
        data: result,
      }
      setSessionMessages(prev => ({
        ...prev,
        [targetSessionId]: (prev[targetSessionId] || []).map(m =>
          m.id === streamMsgId ? assistantMessage : m
        ),
      }))

      // Update sessions list snippet
      api.get('/chat/sessions', 10000)
        .then(r => setSessions(r.sessions || []))
        .catch(() => {})
    } catch (err) {
      if (err.name === 'AbortError' || controller.signal.aborted) {
        const stoppedMessage = {
          id: streamMsgId,
          role: 'assistant',
          content: streamedText ? `${streamedText}\n\n_(Stopped by user)_` : 'Response generation stopped by user.',
          stopped: true,
        }
        setSessionMessages(prev => ({
          ...prev,
          [targetSessionId]: (prev[targetSessionId] || []).map(m =>
            m.id === streamMsgId ? stoppedMessage : m
          ),
        }))
      } else {
        const errorMessage = {
          id: streamMsgId,
          role: 'assistant',
          content: `I couldn't complete that request. ${err.message}`,
          error: true,
        }
        setSessionMessages(prev => ({
          ...prev,
          [targetSessionId]: (prev[targetSessionId] || []).map(m =>
            m.id === streamMsgId ? errorMessage : m
          ),
        }))
      }
    } finally {
      delete inFlightRef.current[targetSessionId]
      setInFlightMap(prev => {
        const next = { ...prev }
        delete next[targetSessionId]
        return next
      })
    }
  }

  // Stop Query Handler for the currently viewed session
  const stopQuery = () => {
    const active = inFlightRef.current[sessionId]
    if (active) {
      active.abort()
      notify('info', 'Generation stopped.')
    }
  }

  // Current session's messages and in-flight state
  const currentMessages = sessionMessages[sessionId] || []
  const isCurrentSessionSending = Boolean(inFlightMap[sessionId])

  return (
    <div className={`app-root theme-${theme}`}>
      <BackgroundScene theme={theme} />
      <input
        ref={fileInputRef}
        type="file"
        multiple
        hidden
        onChange={e => addFiles(Array.from(e.target.files || []))}
      />

      {/* Collapsible Sidebar */}
      <Sidebar
        page={page}
        setPage={setPage}
        sessions={sessions}
        sessionId={sessionId}
        onSelectSession={loadSession}
        onNewChat={startNewChat}
        onDeleteSession={deleteSession}
        onClearAllSessions={clearAllSessions}
        documentsCount={documents.length}
        activeJobsCount={
          activeJobs.filter(j => ['queued', 'processing', 'cancel_requested'].includes(j.status)).length
        }
        health={health}
        healthError={healthError}
        mobileOpen={mobileNav}
        onCloseMobile={() => setMobileNav(false)}
        isCollapsed={isSidebarCollapsed}
        theme={theme}
      />

      {/* Main Workspace Area */}
      <div className={`main-workspace ${isSidebarCollapsed ? 'workspace-fullwidth' : ''}`}>
        <TopBar
          page={page}
          onToggleSidebar={() => setIsSidebarCollapsed(v => !v)}
          isSidebarCollapsed={isSidebarCollapsed}
          onOpenMobile={() => setMobileNav(true)}
          onRefresh={() => refresh()}
          theme={theme}
          onToggleTheme={() => setTheme(t => (t === 'light' ? 'dark' : 'light'))}
          hasMessages={currentMessages.length > 0}
          onDeleteCurrentChat={() => deleteSession(sessionId)}
        />

        <main className="main-viewport">
          <AnimatePresence mode="wait">
            {page === 'chat' && (
              <motion.div
                key="chat-view"
                className="view-wrapper"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.15 }}
              >
                <ChatWorkspace
                  messages={currentMessages}
                  question={question}
                  setQuestion={setQuestion}
                  onSend={ask}
                  onStop={stopQuery}
                  isSending={isCurrentSessionSending}
                  canAsk={canAsk}
                  scopeMode={scopeMode}
                  setScopeMode={setScopeMode}
                  indexedDocs={indexedDocs}
                  indexedChunks={indexedChunks}
                  activeIds={activeIds}
                  onSelectDoc={val => {
                    setSelectedIds(val ? [val] : [])
                  }}
                  onToggleCompareDoc={docId => {
                    setSelectedIds(prev =>
                      prev.includes(docId) ? prev.filter(x => x !== docId) : [...prev, docId]
                    )
                  }}
                  onUploadClick={() => fileInputRef.current?.click()}
                  theme={theme}
                />
              </motion.div>
            )}

            {page === 'library' && (
              <motion.div
                key="library-view"
                className="view-wrapper"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.15 }}
              >
                <DocumentLibrary
                  documents={documents}
                  indexedDocs={indexedDocs}
                  indexedChunks={indexedChunks}
                  loading={loading}
                  uploading={uploading}
                  onUploadClick={() => fileInputRef.current?.click()}
                  onDeleteDoc={deleteDoc}
                />
              </motion.div>
            )}

            {page === 'queue' && (
              <motion.div
                key="queue-view"
                className="view-wrapper"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.15 }}
              >
                <ProcessingQueue
                  activeJobs={activeJobs}
                  indexedDocsCount={indexedDocs.length}
                  onRefresh={() => refresh()}
                  onUploadClick={() => fileInputRef.current?.click()}
                  onJobAction={jobAction}
                />
              </motion.div>
            )}
          </AnimatePresence>
        </main>
      </div>

      {/* Toast Notification Container */}
      <AnimatePresence>
        {notice && (
          <motion.div
            className={`toast-alert toast-${notice.type}`}
            initial={{ opacity: 0, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 10 }}
          >
            <span className="toast-icon">
              {notice.type === 'success' ? (
                <Check size={16} />
              ) : notice.type === 'error' ? (
                <AlertCircle size={16} />
              ) : (
                <CircleHelp size={16} />
              )}
            </span>
            <span className="toast-text">{notice.text}</span>
            <button className="toast-dismiss" onClick={() => setNotice(null)} type="button">
              <X size={14} />
            </button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

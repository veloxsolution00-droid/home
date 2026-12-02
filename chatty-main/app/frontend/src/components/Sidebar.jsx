import { useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import {
  Activity,
  ChevronDown,
  FolderOpen,
  MessageSquare,
  Plus,
  Trash2,
  X,
  HardDrive
} from 'lucide-react'
import logoDark from '../assets/logo_dark.png'
import logoLight from '../assets/logo_light.png'

export default function Sidebar({
  page,
  setPage,
  sessions,
  sessionId,
  onSelectSession,
  onNewChat,
  onDeleteSession,
  onClearAllSessions,
  documentsCount,
  activeJobsCount,
  health,
  healthError,
  mobileOpen,
  onCloseMobile,
  isCollapsed,
  theme = 'light',
}) {
  const [showSystem, setShowSystem] = useState(false)
  const statusOk = health?.status === 'ok'
  const gatewayConnected = Boolean(health) && !healthError
  const ollama = health?.ollama || {}
  const localModelsReady = !!(
    ollama.available &&
    ollama.generation_model_available &&
    ollama.embedding_model_available
  )

  if (isCollapsed) return null

  return (
    <>
      <aside className={`app-sidebar ${mobileOpen ? 'sidebar-mobile-open' : ''}`}>
        {/* Brand Header */}
        <div className="sidebar-brand-header">
          <div className="brand-logo-container">
            <img
              src={theme === 'dark' ? logoLight : logoDark}
              alt="DOC AI"
              className="brand-logo-img"
            />
          </div>
          <div className="brand-titles">
            <span className="brand-main-title">
              DOC<span className="brand-accent">AI</span>
            </span>
            <span className="brand-sub-title">Private Intelligence</span>
          </div>
          <button
            className="mobile-close-btn"
            onClick={onCloseMobile}
            title="Close sidebar"
            type="button"
          >
            <X size={18} />
          </button>
        </div>

        {/* New Chat Button */}
        <div className="sidebar-action-wrap">
          <button className="new-chat-btn" onClick={onNewChat} type="button">
            <Plus size={16} />
            <span>New conversation</span>
            <kbd className="shortcut-kbd">+</kbd>
          </button>
        </div>

        {/* Main Navigation */}
        <div className="sidebar-section-label">Workspace</div>
        <nav className="sidebar-nav">
          <button
            className={`nav-button ${page === 'chat' ? 'is-active' : ''}`}
            onClick={() => {
              setPage('chat')
              onCloseMobile()
            }}
            type="button"
          >
            {page === 'chat' && (
              <motion.span
                layoutId="sidebar-active-pill"
                className="nav-active-pill"
                transition={{ type: 'spring', stiffness: 420, damping: 32 }}
              />
            )}
            <MessageSquare size={16} />
            <span>Chat</span>
          </button>

          <button
            className={`nav-button ${page === 'library' ? 'is-active' : ''}`}
            onClick={() => {
              setPage('library')
              onCloseMobile()
            }}
            type="button"
          >
            {page === 'library' && (
              <motion.span
                layoutId="sidebar-active-pill"
                className="nav-active-pill"
                transition={{ type: 'spring', stiffness: 420, damping: 32 }}
              />
            )}
            <FolderOpen size={16} />
            <span>Document library</span>
            {documentsCount > 0 && <span className="nav-badge">{documentsCount}</span>}
          </button>

          <button
            className={`nav-button ${page === 'queue' ? 'is-active' : ''}`}
            onClick={() => {
              setPage('queue')
              onCloseMobile()
            }}
            type="button"
          >
            {page === 'queue' && (
              <motion.span
                layoutId="sidebar-active-pill"
                className="nav-active-pill"
                transition={{ type: 'spring', stiffness: 420, damping: 32 }}
              />
            )}
            <Activity size={16} />
            <span>Processing queue</span>
            {activeJobsCount > 0 && <span className="nav-badge pulse-badge">{activeJobsCount}</span>}
          </button>
        </nav>

        {/* Recent Conversations */}
        <div className="sidebar-section-label history-heading">
          <span>RECENT CONVERSATIONS</span>
          {sessions.length > 0 && onClearAllSessions && (
            <button
              className="clear-all-sessions-btn"
              onClick={onClearAllSessions}
              title="Delete all conversation history"
              type="button"
            >
              Clear
            </button>
          )}
        </div>
        <div className="sidebar-history-list">
          {sessions.slice(0, 20).map(s => {
            const isActive = s.session_id === sessionId
            return (
              <div
                key={s.session_id}
                className={`history-row ${isActive ? 'history-active' : ''}`}
              >
                <button
                  className="history-select-btn"
                  onClick={() => {
                    onSelectSession(s.session_id)
                    onCloseMobile()
                  }}
                  title={s.last_message || 'Conversation'}
                  type="button"
                >
                  <MessageSquare size={13} className="history-icon" />
                  <span className="history-text">
                    {(s.last_message || 'New conversation').slice(0, 32)}
                  </span>
                </button>
                <button
                  className="history-delete-btn"
                  title="Delete conversation"
                  onClick={e => onDeleteSession(s.session_id, e)}
                  type="button"
                  aria-label="Delete conversation"
                >
                  <Trash2 size={13} />
                </button>
              </div>
            )
          })}
          {!sessions.length && (
            <div className="history-empty">Saved conversations will appear here.</div>
          )}
        </div>

        {/* Sidebar Footer / System Status */}
        <div className="sidebar-footer">
          <button
            className="system-status-btn"
            onClick={() => setShowSystem(v => !v)}
            type="button"
          >
            <span
              className={`status-indicator-dot ${
                statusOk ? 'dot-online' : gatewayConnected ? 'dot-warn' : 'dot-offline'
              }`}
            />
            <span className="status-title">System Status</span>
            <span className="status-label">
              {statusOk ? 'Online' : gatewayConnected ? 'Degraded' : 'Offline'}
            </span>
            <ChevronDown size={14} className={`chevron-icon ${showSystem ? 'rotate-180' : ''}`} />
          </button>

          <AnimatePresence>
            {showSystem && (
              <motion.div
                className="system-dropdown-card"
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.2 }}
              >
                <div className="sys-row">
                  <span>FastAPI Gateway</span>
                  <b className={gatewayConnected ? 'text-good' : 'text-bad'}>
                    {gatewayConnected ? 'Connected' : 'Unavailable'}
                  </b>
                </div>
                <div className="sys-row">
                  <span>Ollama LLM Engine</span>
                  <b className={localModelsReady ? 'text-good' : 'text-warn'}>
                    {localModelsReady ? 'Ready' : 'Check models'}
                  </b>
                </div>
                <div className="sys-row">
                  <span>Generation Model</span>
                  <b>{ollama.generation_model || '—'}</b>
                </div>
                <div className="sys-row">
                  <span>Embedding Model</span>
                  <b>{ollama.embedding_model || '—'}</b>
                </div>
                <div className="sys-row">
                  <span>Indexed Chunks</span>
                  <b>{health?.chromadb?.count ?? '—'}</b>
                </div>
                {healthError && <p className="sys-error">{healthError}</p>}
              </motion.div>
            )}
          </AnimatePresence>

          <div className="workspace-user-card">
            <div className="user-card-avatar">
              <img
                src={theme === 'dark' ? logoLight : logoDark}
                alt="DOC AI"
                className="user-card-logo"
              />
            </div>
            <div className="user-card-info">
              <b>DOC AI Workspace</b>
              <span>Local</span>
            </div>
          </div>
        </div>
      </aside>

      {mobileOpen && <div className="sidebar-backdrop" onClick={onCloseMobile} />}
    </>
  )
}

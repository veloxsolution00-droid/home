import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowUp,
  Square,
  ShieldCheck,
  HardDrive,
  BookOpen,
  AlertCircle,
  Paperclip
} from 'lucide-react'

export default function Composer({
  question,
  setQuestion,
  onSend,
  onStop,
  isSending,
  canAsk,
  scopeMode,
  setScopeMode,
  indexedDocs,
  activeIds,
  onSelectDoc,
  onToggleCompareDoc,
  onUploadClick,
}) {
  const textareaRef = useRef(null)
  const [docSearch, setDocSearch] = useState('')
  const sortedFilteredDocs = useMemo(() => {
    const sorted = [...indexedDocs].sort((a, b) => {
      const ta = String(a.created_at || a.uploaded_at || '')
      const tb = String(b.created_at || b.uploaded_at || '')
      return tb.localeCompare(ta)
    })
    const q = docSearch.trim().toLowerCase()
    return q ? sorted.filter(d => String(d.filename || '').toLowerCase().includes(q)) : sorted
  }, [indexedDocs, docSearch])

  // Auto-resize textarea as user types
  useEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    const newHeight = Math.min(Math.max(el.scrollHeight, 40), 180)
    el.style.height = `${newHeight}px`
  }, [question])

  const handleKeyDown = e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      if (canAsk && !isSending && question.trim()) {
        onSend()
      }
    }
  }

  return (
    <div className="composer-container">
      {/* Scope and Mode Controls Bar */}
      <div className="composer-controls-bar">
        <div className="control-group">
          <label className="control-label">MODE</label>
          <select
            className="chat-select"
            value={scopeMode}
            onChange={e => setScopeMode(e.target.value)}
          >
            <option value="general">General chat</option>
            <option value="selected">Selected document</option>
            <option value="compare">Multiple documents</option>
            <option value="collection">All uploaded documents</option>
          </select>
        </div>

        {scopeMode === 'selected' && (
          <div className="control-group target-doc-group">
            <label className="control-label">TARGET DOCUMENT</label>
            <input
              type="search"
              className="chat-select"
              placeholder="Search documents..."
              aria-label="Search target documents"
              value={docSearch}
              onChange={e => setDocSearch(e.target.value)}
              style={{ marginBottom: 4 }}
            />
            <select
              className="chat-select target-select"
              aria-label="Target document"
              value={activeIds[0] || (sortedFilteredDocs[0]?.document_id || '')}
              onChange={e => onSelectDoc(e.target.value)}
            >
              {sortedFilteredDocs.length === 0 && <option value="">No matching documents</option>}
              {sortedFilteredDocs.map(d => (
                <option key={d.document_id} value={d.document_id}>
                  {d.filename} ({d.chunk_count || 0} chunks)
                </option>
              ))}
            </select>
          </div>
        )}

        {scopeMode === 'general' && (
          <div className="collection-indicator">
            <BookOpen size={13} />
            <span>Answering from general knowledge (documents skipped)</span>
          </div>
        )}

        {scopeMode === 'collection' && (
          <div className="collection-indicator">
            <BookOpen size={13} />
            <span>Searching all {indexedDocs.length} indexed files</span>
          </div>
        )}
      </div>

      {/* Compare Mode Chips Bar (if compare is active) */}
      {scopeMode === 'compare' && (
        <div className="compare-mode-panel">
          <div className="compare-panel-title">
            <span>Select documents to compare ({activeIds.length} selected · min 2):</span>
          </div>
          <div className="compare-chips-list">
            {indexedDocs.map(d => {
              const isChecked = activeIds.includes(d.document_id)
              return (
                <button
                  type="button"
                  key={d.document_id}
                  className={`compare-doc-chip ${isChecked ? 'chip-checked' : ''}`}
                  onClick={() => onToggleCompareDoc(d.document_id)}
                >
                  <span className="chip-check">{isChecked ? '✓' : '+'}</span>
                  <span className="chip-filename">{d.filename}</span>
                </button>
              )
            })}
          </div>
          {activeIds.length < 2 && (
            <div className="compare-warning-note">
              <AlertCircle size={14} /> Select at least two documents above to run comparative analysis.
            </div>
          )}
        </div>
      )}

      {/* Textarea Box */}
      <form
        className={`composer-box ${isSending ? 'is-busy' : ''}`}
        onSubmit={e => {
          e.preventDefault()
          if (canAsk && !isSending && question.trim()) {
            onSend()
          }
        }}
      >
        <textarea
          ref={textareaRef}
          value={question}
          onChange={e => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            !canAsk
              ? scopeMode === 'compare'
                ? 'Select at least two documents above to compare…'
                : 'Upload or select a document for document-only mode…'
              : isSending
              ? 'DOC AI is preparing your answer…'
              : scopeMode === 'general'
              ? 'Ask any general question… (Enter to send, Shift+Enter for newline)'
              : 'Ask a general question or ask about your documents… (Enter to send, Shift+Enter for newline)'
          }
          disabled={!canAsk}
          rows={1}
        />

        <div className="composer-box-footer">
          <div className="composer-badges">
            <span className="badge-item">
              <ShieldCheck size={12} />
              <span>Evidence Grounded</span>
            </span>
            <span className="badge-item">
              <HardDrive size={12} />
              <span>Local Inference</span>
            </span>
          </div>

          <div className="composer-actions">
            {onUploadClick && (
              <button
                type="button"
                className="action-btn attach-action-btn"
                onClick={onUploadClick}
                title="Add documents to library"
                aria-label="Add documents"
              >
                <Paperclip size={15} />
              </button>
            )}
            {isSending && onStop ? (
              <button
                type="button"
                className="chat-stop-btn"
                onClick={onStop}
                title="Stop response generation"
                aria-label="Stop response generation"
              >
                <Square size={10} className="stop-icon" />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="submit"
                className="action-btn send-action-btn"
                disabled={!canAsk || isSending || !question.trim()}
                title="Send query"
              >
                <ArrowUp size={16} />
              </button>
            )}
          </div>
        </div>
      </form>

      <div className="composer-disclaimer">
        DOC AI is private, secure and grounded in your local documents. Verify critical information with the source documents before taking action.
      </div>
    </div>
  )
}

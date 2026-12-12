import { useState } from 'react'
import { motion } from 'motion/react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  BookOpen,
  Check,
  Copy,
  FileText,
  Gauge,
  AlertTriangle,
  RotateCcw
} from 'lucide-react'
import TiltCard from './TiltCard.jsx'
import logoDark from '../assets/logo_dark.png'
import logoLight from '../assets/logo_light.png'

const SOURCE_MODE_LABELS = {
  general_knowledge: 'General Chat',
  single_document: 'Selected Document',
  multi_document: 'Multiple Documents',
  mixed_document_and_general: 'Document + General Knowledge',
}

const PROVENANCE_LABELS = {
  document_supported: 'Document Supported',
  general_knowledge: 'General Knowledge',
  model_interpretation: 'Model Interpretation',
}

export default function ChatMessage({ message, theme = 'light' }) {
  const isUser = message.role === 'user'
  const data = message.data || {}
  const sources = data.sources || data.citations || []
  const retrieval = data.retrieval || {}
  const confidence = data.confidence || {}
  const sourceMode = data.source_mode || message.source_mode
  const sourceModeLabel = SOURCE_MODE_LABELS[sourceMode] || null

  return (
    <motion.div
      className={`message-item ${isUser ? 'user-message-item' : 'assistant-message-item'}`}
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="message-inner">
        <div className="message-avatar-wrap">
          {isUser ? (
            <div className="user-avatar" title="You">
              <span>Y</span>
            </div>
          ) : (
            <div className="assistant-avatar" title="DOC AI">
              <img
                src={theme === 'dark' ? logoLight : logoDark}
                alt="DOC AI"
                className="assistant-avatar-img"
              />
            </div>
          )}
        </div>

        <div className="message-content-wrap">
          <div className="message-header">
            <span className="sender-name">{isUser ? 'You' : 'DOC AI'}</span>
            {!isUser && data.answerability && (
              <span className={`mode-badge answerability-${data.answerability}`}>
                {data.answerability === 'partially_answered'
                  ? 'Partially Answered'
                  : data.answerability === 'ambiguous'
                    ? 'Clarification Needed'
                    : data.answerability === 'unanswerable'
                      ? 'Not Found'
                      : 'Answered'}
              </span>
            )}
            {!isUser && sourceModeLabel && (
              <span className="mode-badge" title="Answer source mode">
                {sourceModeLabel}
              </span>
            )}
            {!isUser && data.response_seconds != null && (
              <span className="message-metric">· {data.response_seconds}s</span>
            )}
            {!isUser && data.response_mode && (
              <span className="mode-badge">{data.response_mode}</span>
            )}
          </div>

          {isUser ? (
            <div className="user-text-bubble">
              <p>{message.content}</p>
            </div>
          ) : (
            <div className="assistant-body">
              {(message.memory_cleared || data.memory_cleared || message.memory_notice || data.memory_notice) && (
                <div className="memory-cleared-notice" role="status">
                  <RotateCcw size={13} />
                  <span>
                    {message.memory_notice || data.memory_notice || 'The previous memory has been cleared.'}
                  </span>
                </div>
              )}

              {message.stopped && (
                <div className="stopped-notice">
                  <AlertTriangle size={13} />
                  <span>Response stopped by user.</span>
                </div>
              )}

              <div className="markdown-render">
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  components={{
                    pre({ children, ...props }) {
                      return <CodeBlock {...props}>{children}</CodeBlock>
                    },
                  }}
                >
                  {message.content}
                </ReactMarkdown>

                {(data.comparison_markdown || message.comparison_markdown) && (
                  <div className="comparison-table-wrapper" style={{ marginTop: '1rem' }}>
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {data.comparison_markdown || message.comparison_markdown}
                    </ReactMarkdown>
                  </div>
                )}
              </div>

              {message.error && (
                <div className="error-callout">
                  <span>Please check that the local FastAPI and Ollama services are active.</span>
                </div>
              )}

              {/* Citations & Evidence Accordion */}
              {sources.length > 0 && (
                <details className="evidence-accordion">
                  <summary>
                    <BookOpen size={14} />
                    <span>Evidence Sources</span>
                    <span className="count-pill">{sources.length}</span>
                  </summary>
                  <div className="evidence-cards">
                    {sources.map((s, i) => {
                      const pct = s.relevance_score != null
                        ? Math.max(0, Math.min(100, Number(s.relevance_score) * 100))
                        : null
                      return (
                        <TiltCard className="evidence-card" maxTilt={4} key={i}>
                          <div className="evidence-card-header">
                            <div className="evidence-title">
                              <span className="evidence-rank">[{s.rank || i + 1}]</span>
                              <span className="evidence-filename" title={s.filename}>
                                {s.filename || 'Source Document'}
                              </span>
                            </div>
                            {pct != null && (
                              <span className="relevance-score" title="Relevance Score">
                                {pct.toFixed(0)}% match
                              </span>
                            )}
                          </div>
                          {pct != null && (
                            <div className="evidence-meter-track" aria-hidden="true">
                              <div className="evidence-meter-fill" style={{ width: `${pct}%` }} />
                            </div>
                          )}
                          <div className="evidence-location">
                            <FileText size={12} />
                            <span>{s.source_location || 'Location in document'}</span>
                          </div>
                          {s.supporting_text && (
                            <div className="evidence-snippet">
                              <p>"{s.supporting_text.replace(/^\s*\[Document:[^\]\n]*\]\s*/, '').trim()}"</p>
                            </div>
                          )}
                        </TiltCard>
                      )
                    })}
                  </div>
                </details>
              )}

              {/* Diagnostics Accordion */}
              {(confidence.label ||
                retrieval.selected_chunks != null ||
                data.claims?.length > 0 ||
                data.coverage ||
                data.response_mode) && (
                <details className="evidence-accordion diagnostics-accordion">
                  <summary>
                    <Gauge size={14} />
                    <span>Answer Diagnostics & Verification</span>
                  </summary>
                  <div className="diagnostic-details">
                    <div className="diag-grid">
                      {data.response_mode && (
                        <div className="diag-cell">
                          <label>Response Mode</label>
                          <strong>{data.response_mode} ({data.max_tokens || '—'} tokens)</strong>
                        </div>
                      )}
                      {confidence.label && (
                        <div className="diag-cell">
                          <label>Evidence Confidence (Heuristic)</label>
                          <strong>
                            {confidence.label}
                            {typeof confidence.score === 'number'
                              ? ` · ${(confidence.score * 100).toFixed(0)}%`
                              : ''}
                          </strong>
                        </div>
                      )}
                      {retrieval.selected_chunks != null && (
                        <div className="diag-cell">
                          <label>Retrieved Passages</label>
                          <strong>
                            {retrieval.selected_chunks} / {retrieval.candidate_chunks || '—'}
                          </strong>
                        </div>
                      )}
                      {data.status && (
                        <div className="diag-cell">
                          <label>Evaluation Status</label>
                          <strong>{data.status}</strong>
                        </div>
                      )}
                    </div>

                    {confidence.label && (
                      <p className="diag-note">
                        This is a heuristic evidence alignment score, not a calibrated statistical probability.
                      </p>
                    )}

                    {data.claims?.length > 0 && (
                      <div className="claims-list">
                        <label className="section-sublabel">Claim Verification ({data.claims.length})</label>
                        {data.claims.map((c, i) => (
                          <div className="claim-item" key={i}>
                            <div className="claim-meta">
                              <b>{c.claim_id || `Claim ${i + 1}`}</b>
                              {c.provenance && (
                                <span className={`mode-badge provenance-${c.provenance}`}>
                                  {PROVENANCE_LABELS[c.provenance] || c.provenance}
                                </span>
                              )}
                              <span className={`claim-status ${String(c.status || '').toLowerCase()}`}>
                                {c.status}
                              </span>
                            </div>
                            <p className="claim-text">{c.clean_text || c.text}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </details>
              )}
            </div>
          )}
        </div>
      </div>
    </motion.div>
  )
}

function CodeBlock({ children, ...props }) {
  const [copied, setCopied] = useState(false)
  const codeString = String(children?.props?.children || children || '')

  const handleCopy = () => {
    if (!codeString) return
    navigator.clipboard.writeText(codeString)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  return (
    <div className="code-block-wrap">
      <div className="code-block-header">
        <span className="code-lang">Code</span>
        <button
          className="copy-code-btn"
          onClick={handleCopy}
          type="button"
          title="Copy to clipboard"
        >
          {copied ? <Check size={13} /> : <Copy size={13} />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre {...props}>
        <code>{children}</code>
      </pre>
    </div>
  )
}

import { useRef, useEffect } from 'react'
import { motion } from 'motion/react'
import {
  BookOpen,
  Zap,
  Gauge,
  ShieldCheck,
  Sparkles,
  Square,
  ArrowUpRight,
  GitCompare,
  FileSearch,
  ListChecks
} from 'lucide-react'
import Orb from './Orb.jsx'
import ChatMessage from './ChatMessage.jsx'
import Composer from './Composer.jsx'
import TiltCard from './TiltCard.jsx'
import logoDark from '../assets/logo_dark.png'
import logoLight from '../assets/logo_light.png'

export default function ChatWorkspace({
  messages,
  question,
  setQuestion,
  onSend,
  onStop,
  isSending,
  canAsk,
  scopeMode,
  setScopeMode,
  responseMode,
  setResponseMode,
  responseModes,
  indexedDocs,
  indexedChunks,
  activeIds,
  onSelectDoc,
  onToggleCompareDoc,
  onUploadClick,
  theme = 'light',
}) {
  const chatBottomRef = useRef(null)

  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, isSending])

  const primaryDoc =
    indexedDocs.find(d => d.document_id === activeIds[0]) || indexedDocs[0]

  const starterPrompts = [
    {
      icon: FileSearch,
      eyebrow: 'KEY INSIGHTS',
      title: primaryDoc
        ? `Summarize ${primaryDoc.filename}`
        : 'Executive document briefing',
      prompt: primaryDoc
        ? `Summarize the key accomplishments, figures, and main takeaways in ${primaryDoc.filename}.`
        : 'Summarize the key findings and most important facts in the uploaded documents.',
      action: () => {},
    },
    {
      icon: ListChecks,
      eyebrow: 'EXACT EXTRACTION',
      title: 'Extract metrics & verified facts',
      prompt: 'List the most important numbers, dates, entities, and financial or technical metrics with citations.',
      action: () => {},
    },
    {
      icon: GitCompare,
      eyebrow: indexedDocs.length >= 2 ? 'MULTI-DOC ANALYSIS' : 'DEEP ANALYSIS',
      title:
        indexedDocs.length >= 2
          ? 'Cross-check across your library'
          : 'Inspect risks, policies & clauses',
      prompt:
        indexedDocs.length >= 2
          ? 'Compare key themes, figures, and differences across the indexed documents.'
          : 'What key risks, policies, or constraints are stated in this document?',
      action: () => {
        if (indexedDocs.length >= 2 && scopeMode !== 'compare') {
          setScopeMode('collection')
        }
      },
    },
  ]

  const handleUseStarter = item => {
    item.action?.()
    setQuestion(item.prompt)
  }

  return (
    <div className="chat-workspace">
      {/* Scrollable Conversation Stream */}
      <div className="messages-scroll-area">
        {messages.length === 0 ? (
          <motion.div
            className="welcome-hero"
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
          >
            <Orb theme={theme} />

            <div className="welcome-tag">
              <Sparkles size={13} />
              <span>UNIVERSAL DOCUMENT INTELLIGENCE</span>
            </div>

            <h1 className="welcome-title">
              What do you want to <span>explore today?</span>
            </h1>

            <p className="welcome-desc">
              Ask grounded questions across your private documents with verifiable citations.
            </p>

            <div className="welcome-metrics-row">
              <div className="metric-chip">
                <BookOpen size={13} />
                <span>{indexedDocs.length} Documents Indexed</span>
              </div>
              <div className="metric-chip">
                <Zap size={13} />
                <span>{indexedChunks.toLocaleString()} Searchable Passages</span>
              </div>
              <div className="metric-chip">
                <Gauge size={13} />
                <span>
                  {responseModes.find(m => m.id === responseMode)?.badge || '1,024'} Max Tokens
                </span>
              </div>
              <div className="metric-chip">
                <ShieldCheck size={13} />
                <span>Local & Secure</span>
              </div>
            </div>

            {indexedDocs.length > 0 && (
              <div className="starter-cards-grid">
                {starterPrompts.map((item, idx) => {
                  const Icon = item.icon
                  return (
                    <TiltCard
                      key={idx}
                      as="button"
                      type="button"
                      maxTilt={6}
                      className="starter-card"
                      onClick={() => handleUseStarter(item)}
                    >
                      <div className="starter-card-top">
                        <span className="starter-icon-pill">
                          <Icon size={14} />
                        </span>
                        <span className="starter-eyebrow">{item.eyebrow}</span>
                        <ArrowUpRight size={14} className="starter-arrow" />
                      </div>
                      <strong className="starter-title">{item.title}</strong>
                      <span className="starter-preview">{item.prompt}</span>
                    </TiltCard>
                  )
                })}
              </div>
            )}
          </motion.div>
        ) : (
          <div className="messages-stream">
            {messages.map((m, idx) => (
              <ChatMessage key={idx} message={m} theme={theme} />
            ))}

            {isSending && (
              <motion.div
                className="message-item assistant-message-item thinking-item"
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.25 }}
              >
                <div className="message-inner">
                  <div className="message-avatar-wrap">
                    <div className="assistant-avatar assistant-avatar-active">
                      <img
                        src={theme === 'dark' ? logoLight : logoDark}
                        alt="DOC AI"
                        className="assistant-avatar-img"
                      />
                    </div>
                  </div>
                  <div className="message-content-wrap">
                    <div className="thinking-bubble">
                      <div className="thinking-cube-3d" aria-hidden="true">
                        <span />
                      </div>
                      <div className="thinking-pulse">
                        <span /><span /><span />
                      </div>
                      <span className="thinking-label">
                        Searching evidence &amp; verifying citations…
                      </span>
                      {/* Only one Stop button: in the chat thinking bubble itself */}
                      <button
                        type="button"
                        className="chat-stop-btn"
                        onClick={onStop}
                        title="Stop response generation"
                      >
                        <Square size={10} className="stop-icon" />
                        <span>Stop</span>
                      </button>
                    </div>
                  </div>
                </div>
              </motion.div>
            )}
            <div ref={chatBottomRef} />
          </div>
        )}
      </div>

      {/* Sticky Composer */}
      <Composer
        question={question}
        setQuestion={setQuestion}
        onSend={onSend}
        isSending={isSending}
        canAsk={canAsk}
        scopeMode={scopeMode}
        setScopeMode={setScopeMode}
        responseMode={responseMode}
        setResponseMode={setResponseMode}
        responseModes={responseModes}
        indexedDocs={indexedDocs}
        activeIds={activeIds}
        onSelectDoc={onSelectDoc}
        onToggleCompareDoc={onToggleCompareDoc}
        onUploadClick={onUploadClick}
      />
    </div>
  )
}

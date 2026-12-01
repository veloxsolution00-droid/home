import { useRef, useEffect } from 'react'
import { motion } from 'motion/react'
import {
  BookOpen,
  Zap,
  Gauge,
  ShieldCheck,
  Sparkles,
  Square
} from 'lucide-react'
import Orb from './Orb.jsx'
import ChatMessage from './ChatMessage.jsx'
import Composer from './Composer.jsx'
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
              Ask general questions anytime, explore an uploaded document deeply, or compare across multiple files with verified citations.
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
                  {responseModes.find(m => m.id === responseMode)?.badge || '480'} Max Tokens
                </span>
              </div>
              <div className="metric-chip">
                <ShieldCheck size={13} />
                <span>Local & Secure</span>
              </div>
            </div>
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

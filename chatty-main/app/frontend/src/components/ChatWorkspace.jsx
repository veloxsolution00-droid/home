import { useRef, useEffect } from 'react'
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
          <div className="welcome-hero">
            <Orb theme={theme} />

            <div className="welcome-tag">
              <Sparkles size={13} />
              <span>UNIVERSAL DOCUMENT INTELLIGENCE</span>
            </div>

            <h1 className="welcome-title">
              What do you want to <span>explore today?</span>
            </h1>

            <p className="welcome-desc">
              Ask questions across your private PDF reports, spreadsheets, contracts, text files, and technical records. Every answer is grounded directly in local evidence with citations.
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
                <span>100% Local & Secure</span>
              </div>
            </div>
          </div>
        ) : (
          <div className="messages-stream">
            {messages.map((m, idx) => (
              <ChatMessage key={idx} message={m} theme={theme} />
            ))}

            {isSending && (
              <div className="message-item assistant-message-item thinking-item">
                <div className="message-inner">
                  <div className="message-avatar-wrap">
                    <div className="assistant-avatar">
                      <img
                        src={theme === 'dark' ? logoLight : logoDark}
                        alt="DOC AI"
                        className="assistant-avatar-img"
                      />
                    </div>
                  </div>
                  <div className="message-content-wrap">
                    <div className="thinking-bubble">
                      <div className="thinking-pulse">
                        <span /><span /><span />
                      </div>
                      <span className="thinking-label">
                        Searching local evidence and synthesizing response…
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
              </div>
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
      />
    </div>
  )
}

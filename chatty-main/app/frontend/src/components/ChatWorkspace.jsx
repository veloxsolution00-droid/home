import { useRef, useEffect } from 'react'
import { motion } from 'motion/react'
import {
  BookOpen,
  Zap,
  Gauge,
  ShieldCheck,
  Sparkles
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
            <div ref={chatBottomRef} />
          </div>
        )}
      </div>

      {/* Sticky Composer */}
      <Composer
        question={question}
        setQuestion={setQuestion}
        onSend={onSend}
        onStop={onStop}
        isSending={isSending}
        canAsk={canAsk}
        scopeMode={scopeMode}
        setScopeMode={setScopeMode}
        indexedDocs={indexedDocs}
        activeIds={activeIds}
        onSelectDoc={onSelectDoc}
        onToggleCompareDoc={onToggleCompareDoc}
        onUploadClick={onUploadClick}
      />
    </div>
  )
}

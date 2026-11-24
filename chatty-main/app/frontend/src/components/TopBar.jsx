import {
  PanelLeft,
  RefreshCw,
  Sun,
  Moon,
  Command,
  Trash2
} from 'lucide-react'

export default function TopBar({
  page,
  onToggleSidebar,
  isSidebarCollapsed,
  onOpenMobile,
  onRefresh,
  theme,
  onToggleTheme,
  hasMessages,
  onDeleteCurrentChat,
}) {
  const getPageTitle = () => {
    switch (page) {
      case 'library':
        return 'Document Library'
      case 'queue':
        return 'Processing Queue'
      default:
        return 'Chat'
    }
  }

  return (
    <header className="app-topbar">
      <div className="topbar-left-zone">
        {/* Mobile menu button */}
        <button
          className="topbar-icon-btn mobile-only-btn"
          onClick={onOpenMobile}
          title="Open menu"
          type="button"
        >
          <Command size={18} />
        </button>

        {/* Desktop sidebar toggle button */}
        <button
          className="topbar-icon-btn desktop-only-btn"
          onClick={onToggleSidebar}
          title={isSidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          type="button"
        >
          <PanelLeft size={18} />
        </button>

        <div className="topbar-breadcrumbs">
          <span className="crumb-root">Workspace</span>
          <span className="crumb-divider">/</span>
          <span className="crumb-current">{getPageTitle()}</span>
        </div>
      </div>

      <div className="topbar-right-zone">
        {page === 'chat' && hasMessages && onDeleteCurrentChat && (
          <button
            className="topbar-icon-btn danger-hover-btn"
            onClick={onDeleteCurrentChat}
            title="Delete this conversation"
            type="button"
            aria-label="Delete this conversation"
          >
            <Trash2 size={16} />
          </button>
        )}

        <div className="secure-badge" title="Local offline intelligence">
          <span className="secure-dot" />
          <span>100% LOCAL & PRIVATE</span>
        </div>

        <button
          className="topbar-icon-btn"
          onClick={onToggleTheme}
          title={`Switch to ${theme === 'light' ? 'Dark' : 'Light'} theme`}
          type="button"
          aria-label="Toggle theme"
        >
          {theme === 'light' ? <Moon size={17} /> : <Sun size={17} />}
        </button>

        <button
          className="topbar-icon-btn"
          onClick={onRefresh}
          title="Refresh library and queue"
          type="button"
          aria-label="Refresh data"
        >
          <RefreshCw size={17} />
        </button>
      </div>
    </header>
  )
}

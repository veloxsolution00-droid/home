import { useState } from 'react'
import {
  BookOpen,
  FileText,
  FolderOpen,
  HardDrive,
  LoaderCircle,
  Search,
  Trash2,
  UploadCloud,
  Zap,
  AlertCircle
} from 'lucide-react'
import TiltCard from './TiltCard.jsx'

const fmtBytes = n => (n == null ? '—' : `${(n / 1048576).toFixed(1)} MB`)

export default function DocumentLibrary({
  documents,
  indexedDocs,
  indexedChunks,
  loading,
  uploading,
  onUploadClick,
  onDeleteDoc,
}) {
  const [searchQuery, setSearchQuery] = useState('')

  const filteredDocs = documents.filter(d =>
    (d.filename || '').toLowerCase().includes(searchQuery.toLowerCase())
  )

  return (
    <div className="page-layout">
      {/* Page Heading */}
      <div className="page-header-row">
        <div>
          <div className="page-eyebrow">KNOWLEDGE BASE</div>
          <h1 className="page-main-title">
            Document <em>Library</em>
          </h1>
          <p className="page-subtitle">
            Securely manage local files. Every document is parsed and indexed directly on this machine.
          </p>
        </div>
        <button
          className="btn-primary"
          onClick={onUploadClick}
          disabled={uploading}
          type="button"
        >
          {uploading ? (
            <LoaderCircle className="spin-icon" size={16} />
          ) : (
            <UploadCloud size={16} />
          )}
          <span>Add documents</span>
        </button>
      </div>

      {/* Metrics Row */}
      <div className="stats-dashboard-grid">
        <TiltCard className="metric-card" maxTilt={6}>
          <div className="metric-icon-box">
            <FileText size={18} />
          </div>
          <div className="metric-data">
            <span className="metric-label">TOTAL DOCUMENTS</span>
            <strong className="metric-value">{documents.length}</strong>
          </div>
        </TiltCard>

        <TiltCard className="metric-card" maxTilt={6}>
          <div className="metric-icon-box">
            <BookOpen size={18} />
          </div>
          <div className="metric-data">
            <span className="metric-label">INDEXED FILES</span>
            <strong className="metric-value">{indexedDocs.length}</strong>
          </div>
        </TiltCard>

        <TiltCard className="metric-card" maxTilt={6}>
          <div className="metric-icon-box">
            <Zap size={18} />
          </div>
          <div className="metric-data">
            <span className="metric-label">SEARCHABLE PASSAGES</span>
            <strong className="metric-value">{indexedChunks.toLocaleString()}</strong>
          </div>
        </TiltCard>

        <TiltCard className="metric-card" maxTilt={6}>
          <div className="metric-icon-box">
            <HardDrive size={18} />
          </div>
          <div className="metric-data">
            <span className="metric-label">STORAGE ENGINE</span>
            <strong className="metric-value">Local ChromaDB</strong>
          </div>
        </TiltCard>
      </div>

      {/* Main Document Table Card */}
      <div className="content-container-card">
        <div className="card-top-bar">
          <div>
            <h2 className="card-title">All Local Documents</h2>
            <p className="card-desc">Files are parsed locally and never sent to cloud APIs.</p>
          </div>
          <div className="search-input-wrap">
            <Search size={14} className="search-icon" />
            <input
              type="text"
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
              placeholder="Filter documents…"
              className="search-field"
            />
          </div>
        </div>

        {loading ? (
          <div className="loading-state-container">
            <LoaderCircle className="spin-icon" size={20} />
            <span>Loading document library…</span>
          </div>
        ) : filteredDocs.length === 0 ? (
          <div className="empty-state-box">
            <FolderOpen size={36} className="empty-icon" />
            <h3>{searchQuery ? 'No matching documents' : 'Your library is empty'}</h3>
            <p>
              {searchQuery
                ? 'Try a different search term.'
                : 'Upload your first PDF or document to start building your offline knowledge base.'}
            </p>
            {!searchQuery && (
              <button
                className="btn-primary compact-btn"
                onClick={onUploadClick}
                disabled={uploading}
                type="button"
              >
                <UploadCloud size={14} />
                <span>Upload files</span>
              </button>
            )}
          </div>
        ) : (
          <div className="document-rows-list">
            {filteredDocs.map(doc => {
              const meta = doc.source_metadata || doc.metadata || {}
              const coverage = meta.extraction_coverage || meta.extraction_audit || {}
              const coverageStatus = coverage.coverage_status || coverage.status
              const ratio = typeof coverage.coverage_ratio === 'number'
                ? coverage.coverage_ratio
                : (typeof coverage.source_units_total === 'number' && coverage.source_units_total > 0 && typeof coverage.source_units_with_text === 'number')
                  ? coverage.source_units_with_text / coverage.source_units_total
                  : null
              const statusStr = String(doc.processing_status || 'unknown').toLowerCase()

              return (
                <div className="document-item-row" key={doc.document_id}>
                  <div className="doc-icon-container">
                    <FileText size={18} />
                  </div>

                  <div className="doc-info-block">
                    <span className="doc-filename" title={doc.filename}>
                      {doc.filename || 'Untitled document'}
                    </span>
                    <div className="doc-submeta">
                      <span>{fmtBytes(doc.size_bytes)}</span>
                      <span>·</span>
                      <span>{doc.chunk_count || 0} chunks</span>
                      {coverageStatus && (
                        <>
                          <span>·</span>
                          <span className="coverage-pill">
                            Coverage: {coverageStatus.replaceAll('_', ' ')}
                            {typeof ratio === 'number'
                              ? ` (${(ratio * 100).toFixed(0)}%)`
                              : ''}
                          </span>
                        </>
                      )}
                    </div>
                    {doc.processing_error && (
                      <div className="doc-error-note">
                        <AlertCircle size={12} />
                        <span>{doc.processing_error}</span>
                      </div>
                    )}
                  </div>

                  <div className="doc-status-badge">
                    <span className={`status-pill status-${statusStr}`}>
                      {statusStr.replaceAll('_', ' ')}
                    </span>
                  </div>

                  <div className="doc-actions-wrap">
                    <button
                      className="table-action-btn danger-btn"
                      title="Delete document from library"
                      onClick={() => onDeleteDoc(doc.document_id)}
                      type="button"
                    >
                      <Trash2 size={15} />
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}

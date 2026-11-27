import {
  Activity,
  AlertCircle,
  CheckCircle2,
  LoaderCircle,
  Plus,
  RefreshCw,
  Square,
  Trash2
} from 'lucide-react'
import TiltCard from './TiltCard.jsx'

const fmtBytes = n => (n == null ? '—' : `${(n / 1048576).toFixed(1)} MB`)

export default function ProcessingQueue({
  activeJobs,
  indexedDocsCount,
  onRefresh,
  onUploadClick,
  onJobAction,
}) {
  const inProgressCount = activeJobs.filter(j =>
    ['queued', 'processing', 'cancel_requested'].includes(j.status)
  ).length

  const attentionCount = activeJobs.filter(j =>
    ['failed', 'delete_failed'].includes(j.status)
  ).length

  return (
    <div className="page-layout">
      {/* Page Heading */}
      <div className="page-header-row">
        <div>
          <div className="page-eyebrow">INGESTION PIPELINE</div>
          <h1 className="page-main-title">
            Processing <em>Queue</em>
          </h1>
          <p className="page-subtitle">
            Monitor real time document extraction, chunking, embedding and vector indexing.
          </p>
        </div>
        <button className="btn-secondary" onClick={onRefresh} type="button">
          <RefreshCw size={15} />
          <span>Refresh queue</span>
        </button>
      </div>

      {/* Metrics Row */}
      <div className="stats-dashboard-grid">
        <TiltCard className="metric-card" maxTilt={6}>
          <div className="metric-icon-box">
            <Activity size={18} />
          </div>
          <div className="metric-data">
            <span className="metric-label">TOTAL JOBS</span>
            <strong className="metric-value">{activeJobs.length}</strong>
          </div>
        </TiltCard>

        <TiltCard className="metric-card" maxTilt={6}>
          <div className="metric-icon-box">
            <LoaderCircle size={18} className={inProgressCount > 0 ? 'spin-icon' : ''} />
          </div>
          <div className="metric-data">
            <span className="metric-label">IN PROGRESS</span>
            <strong className="metric-value">{inProgressCount}</strong>
          </div>
        </TiltCard>

        <TiltCard className="metric-card" maxTilt={6}>
          <div className="metric-icon-box attention-icon-box">
            <AlertCircle size={18} />
          </div>
          <div className="metric-data">
            <span className="metric-label">NEEDS ATTENTION</span>
            <strong className="metric-value">{attentionCount}</strong>
          </div>
        </TiltCard>

        <TiltCard className="metric-card" maxTilt={6}>
          <div className="metric-icon-box success-icon-box">
            <CheckCircle2 size={18} />
          </div>
          <div className="metric-data">
            <span className="metric-label">INDEXED FILES</span>
            <strong className="metric-value">{indexedDocsCount}</strong>
          </div>
        </TiltCard>
      </div>

      {/* Main Queue Card */}
      <div className="content-container-card">
        <div className="card-top-bar">
          <div>
            <h2 className="card-title">Ingestion Tasks</h2>
            <p className="card-desc">Queue refreshes automatically every few seconds.</p>
          </div>
          <button className="btn-primary compact-btn" onClick={onUploadClick} type="button">
            <Plus size={14} />
            <span>Add files</span>
          </button>
        </div>

        {activeJobs.length === 0 ? (
          <div className="empty-state-box">
            <CheckCircle2 size={36} className="empty-icon success-color" />
            <h3>All caught up</h3>
            <p>There are no active or pending document ingestion jobs.</p>
          </div>
        ) : (
          <div className="jobs-rows-list">
            {activeJobs.map(job => {
              const isActive = ['queued', 'processing'].includes(job.status)
              const isFailed = job.status === 'failed' || job.status === 'delete_failed'
              const canDelete = ['failed', 'cancelled', 'delete_failed'].includes(job.status)
              const statusStr = String(job.status || 'unknown').toLowerCase()

              return (
                <div className="job-item-row" key={job.job_id}>
                  <div className={`job-status-icon ${isFailed ? 'icon-failed' : 'icon-active'}`}>
                    {isFailed ? (
                      <AlertCircle size={18} />
                    ) : (
                      <LoaderCircle size={18} className={isActive ? 'spin-icon' : ''} />
                    )}
                  </div>

                  <div className="job-info-block">
                    <div className="job-title-line">
                      <span className="job-filename">{job.filename || 'File processing'}</span>
                      <span className={`status-pill status-${statusStr}`}>
                        {statusStr.replaceAll('_', ' ')}
                      </span>
                    </div>

                    <div className="progress-bar-wrap">
                      <div
                        className="progress-bar-fill"
                        style={{
                          width: `${Math.max(0, Math.min(100, Number(job.progress || 0)))}%`,
                        }}
                      />
                    </div>

                    <div className="job-meta-line">
                      <span className="job-stage-label">Stage: {job.stage || job.status}</span>
                      <span className="job-percent">
                        {Number(job.progress || 0)}% · {fmtBytes(job.size_bytes)}
                      </span>
                    </div>

                    {job.error && (
                      <div className="job-error-callout">
                        <AlertCircle size={12} />
                        <span>{job.error}</span>
                      </div>
                    )}
                  </div>

                  <div className="job-actions-cluster">
                    {isActive && (
                      <button
                        className="btn-secondary compact-btn"
                        onClick={() => onJobAction(job, 'cancel')}
                        type="button"
                      >
                        <Square size={12} />
                        <span>Stop</span>
                      </button>
                    )}

                    {isFailed && (
                      <button
                        className="btn-secondary compact-btn"
                        onClick={() => onJobAction(job, 'retry')}
                        type="button"
                      >
                        <RefreshCw size={12} />
                        <span>Retry</span>
                      </button>
                    )}

                    {canDelete && (
                      <button
                        className="btn-secondary compact-btn danger-btn"
                        title="Delete failed job"
                        onClick={() => onJobAction(job, 'delete')}
                        type="button"
                      >
                        <Trash2 size={12} />
                        <span>Delete</span>
                      </button>
                    )}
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

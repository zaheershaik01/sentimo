import { useEffect, useMemo, useRef, useState } from 'react'
import { Download, FileText, MessageSquareText, Search, Send, Trash2, UploadCloud } from 'lucide-react'
import { api } from '../api'
import { useAuth } from '../auth'
import { Donut, SentimentPill } from '../components/Charts'
import { ORDER, SENTIMENTS } from '../sentiment'

const EXAMPLES = [
  'Battery life is amazing, totally worth the money!',
  'The product stopped working after two days. Useless.',
  'The box contains a charger and a cable.',
]

const SAMPLE_CSV = 'Text_ID,Product_Description,Product_Type\n'
  + '1001,"Loving the battery on my new iPad, lasts all day #sxsw",9\n'
  + '1002,"Maps app is useless, keeps freezing @mention #sxsw",9\n'
  + '1003,"Apple pop-up store opens at 10am tomorrow {link} #sxsw",7\n'
  + '1004,"Great camera but the screen scratches too easily #sxsw",9\n'

function downloadText(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv;charset=utf-8' }))
  const a = Object.assign(document.createElement('a'), { href: url, download: name })
  a.click()
  URL.revokeObjectURL(url)
}

// The SXSW data contains HTML codes such as &quot; and &amp;; show them as normal characters
const ENTITIES = { '&quot;': '"', '&amp;': '&', '&lt;': '<', '&gt;': '>', '&#39;': "'", '&apos;': "'" }
const showText = (v) => (typeof v === 'string' ? v.replace(/&(quot|amp|lt|gt|#39|apos);/g, (m) => ENTITIES[m]) : v)

const toCsv = (columns, rows) => {
  const esc = (v) => {
    let s = v == null ? '' : String(v)
    // Cells starting with = + - @ would run as formulas in Excel (CSV injection), so prefix them with '
    if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  return [columns.join(','), ...rows.map((r) => columns.map((c) => esc(r[c])).join(','))].join('\n')
}

export default function Dashboard() {
  const { user } = useAuth()
  const [tab, setTab] = useState('text')
  const [ready, setReady] = useState(true)

  // The model loads in the background after the server starts; show a notice until it is ready
  useEffect(() => {
    let timer
    const check = () => api.health()
      .then((h) => { setReady(h.model_ready); if (!h.model_ready) timer = setTimeout(check, 4000) })
      .catch(() => { setReady(false); timer = setTimeout(check, 6000) })
    check()
    return () => clearTimeout(timer)
  }, [])

  return (
    <section className="container dash">
      <div className="dash-head">
        <div>
          <span className="eyebrow">Workspace</span>
          <h1>Hi {user.username}, what shall we read today?</h1>
        </div>
        <div className="tabs" role="tablist">
          <button role="tab" className={tab === 'text' ? 'active' : ''} onClick={() => setTab('text')}>
            <MessageSquareText size={17} /> Single text
          </button>
          <button role="tab" className={tab === 'file' ? 'active' : ''} onClick={() => setTab('file')}>
            <FileText size={17} /> Batch CSV
          </button>
        </div>
      </div>

      {!ready && (
        <div className="alert alert-info">
          <span className="spinner" /> The model is warming up (this takes up to a minute after the server wakes). You can start as soon as it's ready.
        </div>
      )}

      {tab === 'text' ? <TextPanel /> : <FilePanel />}
    </section>
  )
}

function TextPanel() {
  const [text, setText] = useState('')
  const [history, setHistory] = useState([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const run = async (e) => {
    e?.preventDefault()
    if (!text.trim()) return
    setBusy(true)
    setError('')
    try {
      const res = await api.predictText(text.trim())
      setHistory((h) => [{ ...res, id: Date.now() }, ...h].slice(0, 12))
      setText('')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const latest = history[0]

  return (
    <div className="grid-2">
      <form className="card composer" onSubmit={run}>
        <h2>Analyse a review</h2>
        <textarea
          rows={6} maxLength={2000} value={text} placeholder="Paste a product review, tweet or comment…"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) run() }}
        />
        <div className="composer-row">
          <span className="muted small">{text.length}/2000</span>
          <button className="btn btn-primary" disabled={busy || !text.trim()}>
            {busy ? <span className="spinner spinner-light" /> : <>Analyse <Send size={16} /></>}
          </button>
        </div>
        {error && <div className="alert alert-error">{error}</div>}
        <div className="examples">
          <span className="muted small">Try:</span>
          {EXAMPLES.map((ex) => (
            <button type="button" key={ex} className="chip" onClick={() => setText(ex)}>{ex}</button>
          ))}
        </div>
      </form>

      <div className="card result-card">
        {latest ? (
          <>
            <div className="verdict" style={{ '--c': SENTIMENTS[latest.sentiment].color, '--soft': SENTIMENTS[latest.sentiment].soft }}>
              {(() => { const Icon = SENTIMENTS[latest.sentiment].icon; return <Icon size={56} strokeWidth={1.8} /> })()}
              <div>
                <span className="muted small">Predicted sentiment</span>
                <strong>{latest.sentiment}</strong>
              </div>
            </div>
            <p className="quote">“{latest.text.replace(/^["'“”‘’]+|["'“”‘’]+$/g, '')}”</p>
            {history.length > 1 && (
              <>
                <h3 className="small-head">Earlier this session</h3>
                <ul className="history">
                  {history.slice(1).map((h) => (
                    <li key={h.id}><span>{h.text}</span><SentimentPill label={h.sentiment} /></li>
                  ))}
                </ul>
              </>
            )}
          </>
        ) : (
          <div className="empty">
            <MessageSquareText size={40} />
            <p>Your result will appear here.</p>
          </div>
        )}
      </div>
    </div>
  )
}

function FilePanel() {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [filter, setFilter] = useState('All')
  const [query, setQuery] = useState('')

  const pick = (f) => {
    if (!f) return
    setError('')
    if (!f.name.toLowerCase().endsWith('.csv')) return setError('Please choose a .csv file')
    setFile(f)
  }

  const run = async () => {
    setBusy(true)
    setError('')
    try {
      setResult(await api.predictFile(file))
      setFilter('All')
      setQuery('')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const rows = useMemo(() => {
    if (!result) return []
    const q = query.toLowerCase()
    return result.rows.filter((r) =>
      (filter === 'All' || r.Predicted_Sentiment === filter)
      && (!q || Object.values(r).some((v) => String(v ?? '').toLowerCase().includes(q))))
  }, [result, filter, query])

  if (result) {
    const total = result.rows.length
    const cols = result.columns.filter((c) => c !== 'Predicted_Sentiment')
    return (
      <div className="results">
        <div className="card summary">
          <Donut summary={result.summary} />
          <div className="summary-cards">
            {ORDER.map((k) => {
              const n = result.summary[k] || 0
              const s = SENTIMENTS[k]
              return (
                <button key={k} className={`stat ${filter === k ? 'active' : ''}`}
                  style={{ '--c': s.color, '--soft': s.soft }}
                  onClick={() => setFilter(filter === k ? 'All' : k)}>
                  <span className="stat-dot" />
                  <span className="stat-label">{k}</span>
                  <strong>{n}</strong>
                  <span className="muted small">{total ? Math.round((n / total) * 100) : 0}%</span>
                </button>
              )
            })}
          </div>
        </div>

        <div className="card">
          <div className="table-tools">
            <div>
              <h2>{result.filename}</h2>
              <span className="muted small">{rows.length} of {total} rows · text columns: <b>{result.text_column}</b>{filter !== 'All' && ` · ${filter}`}</span>
            </div>
            <div className="tools-right">
              <div className="search">
                <Search size={16} />
                <input placeholder="Search rows…" value={query} onChange={(e) => setQuery(e.target.value)} />
              </div>
              <button className="btn btn-ghost btn-sm"
                onClick={() => downloadText(result.filename.replace(/\.csv$/i, '') + '_predictions.csv', toCsv(result.columns, result.rows))}>
                <Download size={16} /> Download
              </button>
              <button className="btn btn-ghost btn-sm" onClick={() => { setResult(null); setFile(null) }}>
                <Trash2 size={16} /> New file
              </button>
            </div>
          </div>
          <div className="table-wrap stack">
            <table>
              <thead>
                <tr>{cols.map((c) => <th key={c}>{c.replace(/_/g, ' ')}</th>)}<th>Sentiment</th></tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r['Sl.No']}>
                    {cols.map((c) => (
                      <td key={c} data-label={c.replace(/_/g, ' ')}
                        className={typeof r[c] === 'string' && r[c].length > 40 ? 'wide' : ''}>{showText(r[c])}</td>
                    ))}
                    <td data-label="Sentiment"><SentimentPill label={r.Predicted_Sentiment} /></td>
                  </tr>
                ))}
                {!rows.length && <tr><td colSpan={cols.length + 1} className="muted center">No rows match.</td></tr>}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="card upload-card">
      <div
        className={`dropzone ${drag ? 'drag' : ''} ${file ? 'has-file' : ''}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]) }}
      >
        <input ref={inputRef} type="file" accept=".csv" hidden onChange={(e) => pick(e.target.files[0])} />
        <UploadCloud size={48} />
        {file ? (
          <>
            <strong>{file.name}</strong>
            <span className="muted">{(file.size / 1024).toFixed(1)} KB · click to change</span>
          </>
        ) : (
          <>
            <strong>Drop your CSV here, or click to browse</strong>
          </>
        )}
      </div>
      {error && <div className="alert alert-error">{error}</div>}
      <div className="upload-actions">
        <button className="btn btn-link" onClick={() => downloadText('sample_reviews.csv', SAMPLE_CSV)}>
          <Download size={16} /> Download a sample CSV
        </button>
        <button className="btn btn-primary btn-lg" disabled={!file || busy} onClick={run}>
          {busy ? <><span className="spinner spinner-light" /> Classifying…</> : 'Classify file'}
        </button>
      </div>
    </div>
  )
}

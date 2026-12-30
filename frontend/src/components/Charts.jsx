import { ORDER, SENTIMENTS } from '../sentiment'

export function SentimentPill({ label }) {
  const s = SENTIMENTS[label] || SENTIMENTS['Cannot Say']
  const Icon = s.icon
  return (
    <span className="pill" style={{ color: s.color, background: s.soft }}>
      <Icon size={14} strokeWidth={2.4} /> {label}
    </span>
  )
}

// Donut chart of class counts, drawn with SVG stroke-dasharray segments
export function Donut({ summary, size = 200 }) {
  const total = ORDER.reduce((n, k) => n + (summary[k] || 0), 0)
  const r = 42
  const c = 2 * Math.PI * r
  let offset = 0

  return (
    <div className="donut" style={{ width: size, height: size }}>
      <svg viewBox="0 0 100 100" width={size} height={size}>
        <circle cx="50" cy="50" r={r} fill="none" stroke="var(--line)" strokeWidth="12" />
        {total > 0 && ORDER.map((k) => {
          const len = ((summary[k] || 0) / total) * c
          const seg = (
            <circle
              key={k} cx="50" cy="50" r={r} fill="none"
              stroke={SENTIMENTS[k].color} strokeWidth="12"
              strokeDasharray={`${Math.max(len - 1.2, 0)} ${c}`}
              strokeDashoffset={-offset}
              transform="rotate(-90 50 50)"
              className="donut-seg"
            />
          )
          offset += len
          return seg
        })}
      </svg>
      <div className="donut-center">
        <strong>{total}</strong>
        <span>reviews</span>
      </div>
    </div>
  )
}

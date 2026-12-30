import { SentimentPill } from '../components/Charts'

export default function AuthLayout({ title, subtitle, children }) {
  return (
    <section className="auth container">
      <div className="auth-art">
        <h2>Every review has a mood.<br />Sentimo reads it.</h2>
        <div className="auth-pills">
          <SentimentPill label="Positive" />
          <SentimentPill label="Negative" />
          <SentimentPill label="Neutral" />
          <SentimentPill label="Cannot Say" />
        </div>
        <div className="ring ring-1" />
        <div className="ring ring-2" />
      </div>
      <div className="auth-card">
        <h1>{title}</h1>
        <p className="muted">{subtitle}</p>
        {children}
      </div>
    </section>
  )
}

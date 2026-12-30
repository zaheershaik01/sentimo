import { Link } from 'react-router-dom'
import { ArrowRight, Brain, FileSpreadsheet, Gauge, Layers, Sparkles, Wand2 } from 'lucide-react'
import { useAuth } from '../auth'
import { SentimentPill } from '../components/Charts'
import { ORDER, SENTIMENTS } from '../sentiment'

const DEMO = [
  { text: 'Battery on the new tablet lasts all day. Totally worth it!', label: 'Positive', tilt: -3 },
  { text: 'App crashed three times during the keynote demo…', label: 'Negative', tilt: 2 },
  { text: 'Pop-up store opens at 10am near the convention centre.', label: 'Neutral', tilt: -1.5 },
]

const STEPS = [
  { icon: Wand2, title: 'Clean', text: 'Text is lowercased, typos are fixed, stop-words are removed and every word is lemmatised.' },
  { icon: Brain, title: 'Embed', text: 'SBERT (all-mpnet-base-v2) turns the text into a 768-number meaning vector.' },
  { icon: Layers, title: 'Refine', text: 'A deep neural network compresses that vector into 128 sentiment-focused features.' },
  { icon: Gauge, title: 'Decide', text: 'A Boosted Rules classifier picks Positive, Negative, Neutral or Cannot Say.' },
]

const FACTS = [
  { k: 'SBERT', v: 'Sentence-BERT embeddings (all-mpnet-base-v2)' },
  { k: 'DNN', v: 'Dense layers 512 → 256 → 128 feature layer' },
  { k: 'SMOTE', v: 'Balanced classes during training' },
  { k: 'Boosted Rules', v: 'Interpretable rule-based final classifier' },
]

export default function Landing() {
  const { user } = useAuth()

  const cta = user ? '/app' : '/register'

  return (
    <>
      <section className="hero container">
        <div className="hero-copy">
          <span className="eyebrow"><Sparkles size={14} /> SBERT + DNN + Boosted Rules sentiment analysis</span>
          <h1>
            Hear what your customers <em>really</em> feel.
          </h1>
          <p className="lead">
            Drop in product reviews or social posts and Sentimo sorts every one into
            Positive, Negative, Neutral or Cannot Say, in seconds.
          </p>
          <div className="hero-actions">
            <Link to={cta} className="btn btn-primary btn-lg">
              Start analysing <ArrowRight size={18} />
            </Link>
            <a href="#how" className="btn btn-ghost btn-lg">See how it works</a>
          </div>
          <div className="hero-stats">
            <div><strong>768</strong><span>SBERT features per text</span></div>
            <div><strong>4</strong><span>sentiment classes</span></div>
            <div><strong>&lt;1s</strong><span>per review</span></div>
          </div>
        </div>

        <div className="hero-art" aria-hidden="true">
          <div className="blob blob-a" />
          <div className="blob blob-b" />
          {DEMO.map((d, i) => (
            <div key={i} className="review-card" style={{ '--tilt': `${d.tilt}deg`, '--delay': `${i * 0.15}s` }}>
              <p>“{d.text}”</p>
              <SentimentPill label={d.label} />
            </div>
          ))}
        </div>
      </section>

      <section className="container classes">
        {ORDER.map((k) => {
          const s = SENTIMENTS[k]
          const Icon = s.icon
          return (
            <div key={k} className="class-card" style={{ '--c': s.color, '--soft': s.soft }}>
              <span className="class-icon"><Icon size={22} /></span>
              <h3>{k}</h3>
              <p>{s.blurb}</p>
            </div>
          )
        })}
      </section>

      <section id="how" className="container section">
        <div className="section-head">
          <span className="eyebrow">How it works</span>
          <h2>From raw text to a clear verdict</h2>
        </div>
        <ol className="steps">
          {STEPS.map(({ icon: Icon, title, text }, i) => (
            <li key={title} className="step">
              <span className="step-num">0{i + 1}</span>
              <span className="step-icon"><Icon size={22} /></span>
              <h3>{title}</h3>
              <p>{text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section id="model" className="container section model-section">
        <div className="section-head">
          <span className="eyebrow">The model</span>
          <h2>SBERT, a DNN and boosted rules</h2>
          <p className="muted">
            Sentimo combines context-rich <b>SBERT embeddings</b>, <b>DNN-based feature learning</b> and a
            <b> Boosted Rules Classifier</b> that is both accurate and interpretable.
          </p>
        </div>
        <div className="facts">
          {FACTS.map((f) => (
            <div key={f.k} className="fact">
              <strong>{f.k}</strong>
              <span>{f.v}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="container section">
        <div className="cta-band">
          <FileSpreadsheet size={40} />
          <div>
            <h2>Have a spreadsheet of reviews?</h2>
            <p>Upload a CSV with a text column and download it back with a sentiment for every row.</p>
          </div>
          <Link to={cta} className="btn btn-sun btn-lg">Try it now <ArrowRight size={18} /></Link>
        </div>
      </section>
    </>
  )
}

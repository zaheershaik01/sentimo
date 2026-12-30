import { Frown, HelpCircle, Meh, Smile } from 'lucide-react'

// One colour + icon per class, shared by pills, charts and cards
export const SENTIMENTS = {
  Positive: { color: 'var(--pos)', soft: 'var(--pos-soft)', icon: Smile, blurb: 'Happy, satisfied, recommending' },
  Negative: { color: 'var(--neg)', soft: 'var(--neg-soft)', icon: Frown, blurb: 'Complaints, frustration, issues' },
  Neutral: { color: 'var(--neu)', soft: 'var(--neu-soft)', icon: Meh, blurb: 'Factual, no strong feeling' },
  'Cannot Say': { color: 'var(--cs)', soft: 'var(--cs-soft)', icon: HelpCircle, blurb: 'Ambiguous or unclear' },
}

export const ORDER = ['Positive', 'Negative', 'Neutral', 'Cannot Say']

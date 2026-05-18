import { useEffect, useState } from 'react'
import { api } from '../api'
import Spinner from '../components/Spinner'

export default function Tfidf() {
  const [terms, setTerms] = useState(null)
  const [topN, setTopN] = useState(30)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.getTfidf(topN).then(setTerms).catch((e) => setError(e.message))
  }, [topN])

  if (error) return <p className="text-red-600 py-8">{error}</p>
  if (!terms) return <Spinner />

  const maxScore = terms[0]?.score || 1

  return (
    <div>
      <h1 className="text-2xl font-bold mb-2">TF-IDF Terms</h1>
      <p className="text-gray-500 text-sm mb-6">
        Top terms by mean TF-IDF score across the corpus. Higher scores indicate
        more distinctive vocabulary.
      </p>

      <div className="mb-4">
        <select
          value={topN}
          onChange={(e) => setTopN(Number(e.target.value))}
          className="px-3 py-2 border rounded-lg bg-white text-sm"
        >
          {[20, 30, 50, 100].map((n) => (
            <option key={n} value={n}>Top {n}</option>
          ))}
        </select>
      </div>

      <div className="bg-white border rounded-lg divide-y">
        {terms.map((t, i) => (
          <div key={t.term} className="flex items-center gap-4 px-4 py-2">
            <span className="text-xs text-gray-400 w-6 text-right">{i + 1}</span>
            <span className="font-mono text-sm w-48 truncate">{t.term}</span>
            <div className="flex-1">
              <div
                className="h-4 rounded bg-indigo-400 transition-all"
                style={{ width: `${(t.score / maxScore) * 100}%` }}
              />
            </div>
            <span className="text-sm text-gray-600 w-16 text-right font-mono">
              {t.score.toFixed(4)}
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}

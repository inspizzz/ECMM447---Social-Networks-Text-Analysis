import { useEffect, useState } from 'react'
import { api } from '../api'
import PaperCard from '../components/PaperCard'
import Spinner from '../components/Spinner'

const METRICS = [
  { value: 'pagerank', label: 'PageRank' },
  { value: 'betweenness', label: 'Betweenness' },
  { value: 'degree', label: 'Degree' },
]

export default function Centrality() {
  const [metric, setMetric] = useState('pagerank')
  const [topK, setTopK] = useState(20)
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    setLoading(true)
    api
      .getCentrality(metric, topK)
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [metric, topK])

  return (
    <div>
      <h1 className="text-2xl font-bold mb-2">Centrality Leaderboard</h1>
      <p className="text-gray-500 text-sm mb-6">
        Papers ranked by network centrality. PageRank highlights important papers;
        Betweenness identifies bridge papers connecting communities; Degree shows
        broad topical relevance.
      </p>

      <div className="flex gap-3 mb-6">
        <div className="flex rounded-lg border overflow-hidden">
          {METRICS.map((m) => (
            <button
              key={m.value}
              onClick={() => setMetric(m.value)}
              className={`px-4 py-2 text-sm font-medium transition-colors ${
                metric === m.value
                  ? 'bg-indigo-600 text-white'
                  : 'bg-white text-gray-700 hover:bg-gray-50'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        <select
          value={topK}
          onChange={(e) => setTopK(Number(e.target.value))}
          className="px-3 py-2 border rounded-lg bg-white text-sm"
        >
          {[10, 20, 50, 100].map((n) => (
            <option key={n} value={n}>Top {n}</option>
          ))}
        </select>
      </div>

      {error && <p className="text-red-600 mb-4">{error}</p>}
      {loading && <Spinner />}

      {data && !loading && (
        <div className="space-y-3">
          {data.map((entry) => (
            <div key={entry.paper.index} className="flex items-start gap-3">
              <div className="flex-1">
                <PaperCard paper={entry.paper} rank={entry.rank} />
              </div>
              <div className="flex-shrink-0 w-24 text-right pt-4">
                <p className="text-lg font-bold text-indigo-700">{entry.score.toFixed(5)}</p>
                <p className="text-xs text-gray-400 uppercase">{metric}</p>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

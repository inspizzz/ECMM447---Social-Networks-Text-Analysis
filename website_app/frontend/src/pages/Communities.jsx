import { useEffect, useState } from 'react'
import { api } from '../api'
import PaperCard from '../components/PaperCard'
import Spinner from '../components/Spinner'

export default function Communities() {
  const [communities, setCommunities] = useState(null)
  const [expanded, setExpanded] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.getCommunities(1).then(setCommunities).catch((e) => setError(e.message))
  }, [])

  if (error) return <p className="text-red-600 py-8">{error}</p>
  if (!communities) return <Spinner />

  const sorted = [...communities].sort((a, b) => b.size - a.size)

  return (
    <div>
      <h1 className="text-2xl font-bold mb-2">Community Explorer</h1>
      <p className="text-gray-500 text-sm mb-6">
        Louvain communities detected in the similarity network, sorted by size.
        Click to expand and see top papers by PageRank within each community.
      </p>

      <div className="space-y-3">
        {sorted.map((c) => (
          <div key={c.id} className="bg-white border rounded-lg overflow-hidden">
            <button
              onClick={() => setExpanded(expanded === c.id ? null : c.id)}
              className="w-full flex items-center justify-between px-4 py-3 hover:bg-gray-50 transition-colors text-left"
            >
              <div className="flex items-center gap-3">
                <span
                  className="w-4 h-4 rounded-full flex-shrink-0"
                  style={{ backgroundColor: PALETTE[c.id % PALETTE.length] }}
                />
                <span className="font-semibold">
                  Community {c.id}: {c.label}
                </span>
              </div>
              <div className="flex items-center gap-3">
                <span className="text-sm text-gray-500">{c.size} paper{c.size !== 1 && 's'}</span>
                <svg
                  className={`w-4 h-4 text-gray-400 transition-transform ${expanded === c.id ? 'rotate-180' : ''}`}
                  fill="none" viewBox="0 0 24 24" stroke="currentColor"
                >
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                </svg>
              </div>
            </button>
            {expanded === c.id && (
              <div className="px-4 pb-4 space-y-2 border-t">
                <p className="text-xs text-gray-500 pt-3 mb-2">
                  Top {Math.min(10, c.top_papers.length)} papers by PageRank:
                </p>
                {c.top_papers.map((p, i) => (
                  <PaperCard key={p.index} paper={p} rank={i + 1} />
                ))}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}

const PALETTE = [
  '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231',
  '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabed4',
  '#469990', '#dcbeff', '#9A6324', '#800000', '#aaffc3',
  '#808000', '#ffd8b1', '#000075', '#a9a9a9',
]

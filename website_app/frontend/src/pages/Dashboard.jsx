import { useEffect, useState } from 'react'
import { api } from '../api'
import Spinner from '../components/Spinner'

export default function Dashboard() {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.getDashboard().then(setData).catch((e) => setError(e.message))
  }, [])

  if (error)
    return (
      <div className="text-center py-20">
        <p className="text-gray-500 text-lg">No collection loaded yet.</p>
        <p className="text-gray-400 mt-1 text-sm">
          Go to <span className="font-semibold">Run Pipeline</span> to load or run a collection.
        </p>
      </div>
    )
  if (!data) return <Spinner />

  const stats = [
    { label: 'Papers', value: data.paper_count.toLocaleString() },
    { label: 'Date Range', value: data.date_range.length === 2 ? `${data.date_range[0]} → ${data.date_range[1]}` : '—' },
    { label: 'Graph Edges', value: data.edge_count.toLocaleString() },
    { label: 'Communities', value: data.community_count },
    { label: 'Modularity (Q)', value: data.modularity.toFixed(4) },
    { label: 'Topics', value: data.topic_count },
    { label: 'Noise Points', value: data.noise_points.toLocaleString() },
  ]

  const topCats = Object.entries(data.category_counts).slice(0, 12)

  return (
    <div>
      <h1 className="text-2xl font-bold mb-6">Dashboard</h1>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-4 mb-8">
        {stats.map(({ label, value }) => (
          <div key={label} className="bg-white rounded-lg border p-4">
            <p className="text-xs text-gray-500 uppercase tracking-wider">{label}</p>
            <p className="text-xl font-bold mt-1">{value}</p>
          </div>
        ))}
      </div>

      <h2 className="text-lg font-semibold mb-3">Top Categories</h2>
      <div className="bg-white rounded-lg border divide-y">
        {topCats.map(([cat, count]) => (
          <div key={cat} className="flex items-center justify-between px-4 py-2">
            <span className="text-sm font-mono">{cat}</span>
            <div className="flex items-center gap-2">
              <div
                className="h-2 rounded bg-indigo-400"
                style={{ width: `${Math.min(200, (count / topCats[0][1]) * 200)}px` }}
              />
              <span className="text-sm text-gray-600 w-12 text-right">{count}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

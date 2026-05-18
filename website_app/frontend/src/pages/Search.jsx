import { useState } from 'react'
import { api } from '../api'
import PaperCard from '../components/PaperCard'
import Spinner from '../components/Spinner'

export default function Search() {
  const [query, setQuery] = useState('')
  const [topK, setTopK] = useState(10)
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleSearch = async (e) => {
    e.preventDefault()
    if (!query.trim()) return
    setLoading(true)
    setError(null)
    try {
      const data = await api.search(query.trim(), topK)
      setResults(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <h1 className="text-2xl font-bold mb-2">Semantic Paper Search</h1>
      <p className="text-gray-500 text-sm mb-6">
        Enter a natural-language query. The backend embeds it with the same model and
        returns the most similar papers from the loaded collection.
      </p>

      <form onSubmit={handleSearch} className="flex gap-3 mb-6">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="e.g. spiking neural networks for image classification"
          className="flex-1 px-4 py-2 border rounded-lg focus:ring-2 focus:ring-indigo-400 focus:outline-none"
        />
        <select
          value={topK}
          onChange={(e) => setTopK(Number(e.target.value))}
          className="px-3 py-2 border rounded-lg bg-white"
        >
          {[5, 10, 20, 50].map((n) => (
            <option key={n} value={n}>Top {n}</option>
          ))}
        </select>
        <button
          type="submit"
          disabled={loading}
          className="px-6 py-2 bg-indigo-600 text-white rounded-lg font-medium hover:bg-indigo-700 disabled:opacity-50 transition-colors"
        >
          {loading ? 'Searching…' : 'Search'}
        </button>
      </form>

      {error && <p className="text-red-600 mb-4">{error}</p>}
      {loading && <Spinner />}

      {results && !loading && (
        <div className="space-y-3">
          <p className="text-sm text-gray-500">{results.length} result(s)</p>
          {results.map((paper, i) => (
            <PaperCard key={paper.index} paper={paper} rank={i + 1} />
          ))}
        </div>
      )}
    </div>
  )
}

import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import Spinner from '../components/Spinner'

export default function RunPipeline() {
  const [collections, setCollections] = useState(null)
  const [mode, setMode] = useState('cache') // 'cache' | 'fresh'
  const [selectedKey, setSelectedKey] = useState('')
  const [status, setStatus] = useState(null) // RunStatus
  const [polling, setPolling] = useState(false)
  const pollRef = useRef(null)

  // Form fields
  const [query, setQuery] = useState('graph neural networks')
  const [maxPapers, setMaxPapers] = useState(200)
  const [threshold, setThreshold] = useState(0.5)
  const [model, setModel] = useState('all-MiniLM-L6-v2')
  const [source, setSource] = useState('api')
  const [oaiSet, setOaiSet] = useState('')
  const [oaiFrom, setOaiFrom] = useState('')
  const [oaiUntil, setOaiUntil] = useState('')
  const [hdbscanMinCluster, setHdbscanMinCluster] = useState(5)
  const [hdbscanMinSamples, setHdbscanMinSamples] = useState(3)
  const [umapNeighbors, setUmapNeighbors] = useState(15)
  const [umapMinDist, setUmapMinDist] = useState(0.1)
  const [tfidfFeatures, setTfidfFeatures] = useState(5000)

  useEffect(() => {
    api.getCollections().then((data) => {
      setCollections(data)
      if (data.length > 0) setSelectedKey(data[0].key)
    })
  }, [])

  // Polling
  useEffect(() => {
    return () => clearInterval(pollRef.current)
  }, [])

  const startPolling = (runId) => {
    setPolling(true)
    pollRef.current = setInterval(async () => {
      try {
        const s = await api.getRunStatus(runId)
        setStatus(s)
        if (s.status === 'completed' || s.status === 'failed') {
          clearInterval(pollRef.current)
          setPolling(false)
        }
      } catch {
        clearInterval(pollRef.current)
        setPolling(false)
      }
    }, 2000)
  }

  const handleRun = async () => {
    setStatus(null)
    const body = {
      mode,
      cache_key: mode === 'cache' ? selectedKey : null,
      query: mode === 'fresh' ? query : null,
      max_papers: maxPapers,
      threshold,
      embedding_model: model,
      source,
      oai_set: oaiSet,
      oai_from: oaiFrom,
      oai_until: oaiUntil,
      hdbscan_min_cluster_size: hdbscanMinCluster,
      hdbscan_min_samples: hdbscanMinSamples,
      umap_n_neighbors: umapNeighbors,
      umap_min_dist: umapMinDist,
      tfidf_max_features: tfidfFeatures,
    }
    try {
      const result = await api.runPipeline(body)
      setStatus(result)
      startPolling(result.run_id)
    } catch (err) {
      setStatus({ run_id: '', status: 'failed', message: err.message })
    }
  }

  const handleLoad = async () => {
    if (!selectedKey) return
    setStatus(null)
    const body = {
      cache_key: selectedKey,
      threshold,
      hdbscan_min_cluster_size: hdbscanMinCluster,
      hdbscan_min_samples: hdbscanMinSamples,
      umap_n_neighbors: umapNeighbors,
      umap_min_dist: umapMinDist,
      tfidf_max_features: tfidfFeatures,
    }
    try {
      const result = await api.loadCollection(body)
      setStatus(result)
      startPolling(result.run_id)
    } catch (err) {
      setStatus({ run_id: '', status: 'failed', message: err.message })
    }
  }

  return (
    <div>
      <h1 className="text-2xl font-bold mb-2">Run Pipeline</h1>
      <p className="text-gray-500 text-sm mb-6">
        Load a cached collection or run a fresh retrieval from arXiv.
        Tweak analysis parameters below before running.
      </p>

      {/* ── Mode selector ──────────────────── */}
      <div className="flex rounded-lg border overflow-hidden mb-6 w-fit">
        <button
          onClick={() => setMode('cache')}
          className={`px-5 py-2 text-sm font-medium ${mode === 'cache' ? 'bg-indigo-600 text-white' : 'bg-white text-gray-700 hover:bg-gray-50'}`}
        >
          From Cache
        </button>
        <button
          onClick={() => setMode('fresh')}
          className={`px-5 py-2 text-sm font-medium ${mode === 'fresh' ? 'bg-indigo-600 text-white' : 'bg-white text-gray-700 hover:bg-gray-50'}`}
        >
          Fresh Run
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
        {/* ── Left: Source config ──────────── */}
        <div className="bg-white border rounded-lg p-5">
          <h2 className="font-semibold mb-4">Data Source</h2>

          {mode === 'cache' ? (
            <div>
              {!collections ? (
                <Spinner />
              ) : collections.length === 0 ? (
                <p className="text-gray-500 text-sm">No cached collections found.</p>
              ) : (
                <div className="space-y-2">
                  {collections.map((c) => (
                    <label
                      key={c.key}
                      className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-colors ${
                        selectedKey === c.key ? 'border-indigo-500 bg-indigo-50' : 'hover:bg-gray-50'
                      }`}
                    >
                      <input
                        type="radio"
                        name="collection"
                        value={c.key}
                        checked={selectedKey === c.key}
                        onChange={() => setSelectedKey(c.key)}
                        className="mt-1"
                      />
                      <div className="text-sm">
                        <p className="font-medium">&quot;{c.query}&quot;</p>
                        <p className="text-gray-500">
                          {c.actual_count} papers · {c.cached_at?.slice(0, 10)}
                        </p>
                        <p className="text-gray-400 text-xs font-mono">{c.key}</p>
                      </div>
                    </label>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-4">
              <Field label="Search Query">
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  className="input"
                  placeholder="graph neural networks"
                />
              </Field>
              <Field label="Max Papers">
                <input
                  type="number"
                  value={maxPapers}
                  onChange={(e) => setMaxPapers(Number(e.target.value))}
                  min={10} max={10000}
                  className="input w-32"
                />
              </Field>
              <Field label="Source">
                <select value={source} onChange={(e) => setSource(e.target.value)} className="input w-40">
                  <option value="api">arXiv API</option>
                  <option value="oai">OAI-PMH</option>
                </select>
              </Field>
              {source === 'oai' && (
                <>
                  <Field label="OAI Set">
                    <input type="text" value={oaiSet} onChange={(e) => setOaiSet(e.target.value)} className="input" placeholder="cs:cs:NE" />
                  </Field>
                  <Field label="OAI From">
                    <input type="date" value={oaiFrom} onChange={(e) => setOaiFrom(e.target.value)} className="input w-44" />
                  </Field>
                  <Field label="OAI Until">
                    <input type="date" value={oaiUntil} onChange={(e) => setOaiUntil(e.target.value)} className="input w-44" />
                  </Field>
                </>
              )}
              <Field label="Embedding Model">
                <input type="text" value={model} onChange={(e) => setModel(e.target.value)} className="input" />
              </Field>
            </div>
          )}
        </div>

        {/* ── Right: Analysis params ──────── */}
        <div className="bg-white border rounded-lg p-5">
          <h2 className="font-semibold mb-4">Analysis Parameters</h2>
          <div className="space-y-4">
            <Field label="Similarity Threshold (τ)">
              <div className="flex items-center gap-3">
                <input
                  type="range"
                  min={0.1} max={0.95} step={0.05}
                  value={threshold}
                  onChange={(e) => setThreshold(parseFloat(e.target.value))}
                  className="flex-1"
                />
                <span className="text-sm font-mono w-10">{threshold.toFixed(2)}</span>
              </div>
            </Field>

            <Field label="HDBSCAN min_cluster_size">
              <input
                type="number"
                value={hdbscanMinCluster}
                onChange={(e) => setHdbscanMinCluster(Number(e.target.value))}
                min={2} max={100}
                className="input w-24"
              />
            </Field>

            <Field label="HDBSCAN min_samples">
              <input
                type="number"
                value={hdbscanMinSamples}
                onChange={(e) => setHdbscanMinSamples(Number(e.target.value))}
                min={1} max={50}
                className="input w-24"
              />
            </Field>

            <Field label="UMAP n_neighbors">
              <input
                type="number"
                value={umapNeighbors}
                onChange={(e) => setUmapNeighbors(Number(e.target.value))}
                min={5} max={100}
                className="input w-24"
              />
            </Field>

            <Field label="UMAP min_dist">
              <div className="flex items-center gap-3">
                <input
                  type="range"
                  min={0} max={1} step={0.05}
                  value={umapMinDist}
                  onChange={(e) => setUmapMinDist(parseFloat(e.target.value))}
                  className="flex-1"
                />
                <span className="text-sm font-mono w-10">{umapMinDist.toFixed(2)}</span>
              </div>
            </Field>

            <Field label="TF-IDF max features">
              <input
                type="number"
                value={tfidfFeatures}
                onChange={(e) => setTfidfFeatures(Number(e.target.value))}
                min={100} max={50000} step={500}
                className="input w-32"
              />
            </Field>
          </div>
        </div>
      </div>

      {/* ── Action buttons ─────────────────── */}
      <div className="flex gap-4 flex-wrap">
        {mode === 'cache' && (
          <button
            onClick={handleLoad}
            disabled={polling || !selectedKey}
            className="px-8 py-3 bg-emerald-600 text-white rounded-lg font-semibold text-lg hover:bg-emerald-700 disabled:opacity-50 transition-colors"
          >
            {polling ? 'Loading…' : 'Load Collection ( fast )'}
          </button>
        )}
        <button
          onClick={handleRun}
          disabled={polling}
          className="px-8 py-3 bg-indigo-600 text-white rounded-lg font-semibold text-lg hover:bg-indigo-700 disabled:opacity-50 transition-colors"
        >
          {polling ? 'Running…' : 'Run Pipeline ( slow )'}
        </button>
      </div>

      {/* ── Status ────────────────────────── */}
      {status && (
        <div className={`mt-6 p-4 rounded-lg border ${
          status.status === 'completed'
            ? 'bg-green-50 border-green-300'
            : status.status === 'failed'
            ? 'bg-red-50 border-red-300'
            : 'bg-blue-50 border-blue-300'
        }`}>
          <div className="flex items-center gap-3 mb-2">
            {status.status === 'running' && (
              <div className="h-4 w-4 animate-spin rounded-full border-2 border-blue-300 border-t-blue-600" />
            )}
            <div className="flex-1">
              <p className="font-medium capitalize">{status.status}</p>
              <p className="text-sm text-gray-600">{status.message}</p>
            </div>
            {status.status === 'running' && (
              <span className="text-sm font-mono text-blue-700">{status.progress ?? 0}%</span>
            )}
          </div>

          {/* Progress bar */}
          {(status.status === 'running' || status.status === 'completed') && (
            <div className="mt-2">
              <div className="w-full bg-gray-200 rounded-full h-3 overflow-hidden">
                <div
                  className={`h-3 rounded-full transition-all duration-700 ease-in-out ${
                    status.status === 'completed' ? 'bg-green-500' : 'bg-indigo-500'
                  }`}
                  style={{ width: `${status.progress ?? 0}%` }}
                />
              </div>
              {status.stage && status.status === 'running' && (
                <p className="text-xs text-gray-500 mt-1 tracking-wide">{status.stage}</p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function Field({ label, children }) {
  return (
    <div>
      <label className="block text-sm text-gray-600 mb-1">{label}</label>
      {children}
    </div>
  )
}

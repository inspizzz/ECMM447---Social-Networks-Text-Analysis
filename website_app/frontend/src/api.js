const BASE = '';

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  // Collections
  getCollections: () => request('/api/collections'),

  // Run pipeline
  runPipeline: (body) =>
    request('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  // Load cached collection
  loadCollection: (body) =>
    request('/api/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  getRunStatus: (runId) => request(`/api/run/${runId}`),

  // Dashboard
  getDashboard: () => request('/api/dashboard'),

  // Search
  search: (q, topK = 10) =>
    request(`/api/search?q=${encodeURIComponent(q)}&top_k=${topK}`),

  // Communities
  getCommunities: (minSize = 1) =>
    request(`/api/communities?min_size=${minSize}`),

  // Centrality
  getCentrality: (metric = 'pagerank', topK = 20) =>
    request(`/api/centrality?metric=${metric}&top_k=${topK}`),

  // TF-IDF
  getTfidf: (topN = 30) => request(`/api/tfidf?top_n=${topN}`),

  // Paper detail
  getPaper: (index) => request(`/api/papers/${index}`),

  // Visualisations
  getVisualisations: () => request('/api/visualisations'),
};

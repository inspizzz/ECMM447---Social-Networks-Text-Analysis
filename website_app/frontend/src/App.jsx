import { Routes, Route, NavLink } from 'react-router-dom'
import Dashboard from './pages/Dashboard'
import Search from './pages/Search'
import Communities from './pages/Communities'
import Centrality from './pages/Centrality'
import Tfidf from './pages/Tfidf'
import Visualisations from './pages/Visualisations'
import RunPipeline from './pages/RunPipeline'

const NAV = [
  { to: '/', label: 'Dashboard' },
  { to: '/search', label: 'Search' },
  { to: '/communities', label: 'Communities' },
  { to: '/centrality', label: 'Centrality' },
  { to: '/tfidf', label: 'TF-IDF' },
  { to: '/visualisations', label: 'Visualisations' },
  { to: '/run', label: 'Run Pipeline' },
]

export default function App() {
  return (
    <div className="min-h-screen flex flex-col">
      {/* ── Navbar ─────────────────────────── */}
      <nav className="bg-indigo-700 text-white shadow-lg">
        <div className="max-w-7xl mx-auto px-4 flex items-center h-14 gap-1">
          <span className="font-bold text-lg mr-6 tracking-tight">LitGraph</span>
          {NAV.map(({ to, label }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `px-3 py-1.5 rounded text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-white/20 text-white'
                    : 'text-indigo-100 hover:bg-white/10'
                }`
              }
            >
              {label}
            </NavLink>
          ))}
        </div>
      </nav>

      {/* ── Main content ──────────────────── */}
      <main className="flex-1 max-w-7xl mx-auto w-full px-4 py-6">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/search" element={<Search />} />
          <Route path="/communities" element={<Communities />} />
          <Route path="/centrality" element={<Centrality />} />
          <Route path="/tfidf" element={<Tfidf />} />
          <Route path="/visualisations" element={<Visualisations />} />
          <Route path="/run" element={<RunPipeline />} />
        </Routes>
      </main>
    </div>
  )
}

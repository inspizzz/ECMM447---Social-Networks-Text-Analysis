export default function PaperCard({ paper, rank }) {
  return (
    <div className="bg-white rounded-lg border border-gray-200 p-4 hover:shadow-md transition-shadow">
      <div className="flex items-start gap-3">
        {rank != null && (
          <span className="flex-shrink-0 w-8 h-8 rounded-full bg-indigo-100 text-indigo-700 font-bold text-sm flex items-center justify-center">
            {rank}
          </span>
        )}
        <div className="flex-1 min-w-0">
          <a
            href={paper.url}
            target="_blank"
            rel="noopener noreferrer"
            className="text-indigo-700 font-semibold hover:underline line-clamp-2"
          >
            {paper.title}
          </a>

          <p className="text-xs text-gray-500 mt-1">
            {paper.authors?.slice(0, 4).join(', ')}
            {paper.authors?.length > 4 && ` +${paper.authors.length - 4} more`}
            {paper.published && ` · ${paper.published.slice(0, 10)}`}
          </p>

          <p className="text-sm text-gray-600 mt-2 line-clamp-3">{paper.abstract}</p>

          <div className="flex flex-wrap items-center gap-2 mt-3">
            {paper.similarity != null && (
              <Badge color="green">Similarity: {paper.similarity.toFixed(3)}</Badge>
            )}
            {paper.community != null && (
              <Badge color="purple">
                Community {paper.community}
                {paper.community_label ? `: ${paper.community_label}` : ''}
              </Badge>
            )}
            {paper.pagerank != null && (
              <Badge color="blue">PR: {paper.pagerank.toFixed(5)}</Badge>
            )}
            {paper.betweenness != null && paper.betweenness > 0 && (
              <Badge color="amber">BW: {paper.betweenness.toFixed(5)}</Badge>
            )}
            {paper.categories?.slice(0, 4).map((c) => (
              <Badge key={c} color="gray">{c}</Badge>
            ))}
          </div>

          <a
            href={paper.url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-block mt-2 text-xs text-indigo-600 hover:underline"
          >
            {paper.arxiv_id} →
          </a>
        </div>
      </div>
    </div>
  )
}

const COLORS = {
  green: 'bg-green-100 text-green-800',
  purple: 'bg-purple-100 text-purple-800',
  blue: 'bg-blue-100 text-blue-800',
  amber: 'bg-amber-100 text-amber-800',
  gray: 'bg-gray-100 text-gray-700',
}

function Badge({ color = 'gray', children }) {
  return (
    <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${COLORS[color]}`}>
      {children}
    </span>
  )
}

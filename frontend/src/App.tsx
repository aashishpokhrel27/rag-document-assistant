import { useCallback, useEffect, useState } from 'react'

const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

type BackendStatus = 'checking' | 'ok' | 'down'

type DocumentItem = {
  id: number
  filename: string
  status: string
  error_message: string | null
  created_at: string
}

type RetrievedChunk = {
  document_id: number
  filename: string
  chunk_index: number
  content: string
  score: number
}

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Request failed'
}

async function requestJson(
  path: string,
  token: string | null,
  init: RequestInit = {},
): Promise<unknown> {
  const headers: Record<string, string> = {
    ...((init.headers as Record<string, string> | undefined) ?? {}),
  }
  if (token) {
    headers['Authorization'] = `Bearer ${token}`
  }
  if (init.body && typeof init.body === 'string') {
    headers['Content-Type'] = 'application/json'
  }
  const response = await fetch(`${API_URL}${path}`, { ...init, headers })
  if (!response.ok) {
    const detail = (await response.json().catch(() => null)) as {
      detail?: string
    } | null
    throw new Error(detail?.detail ?? `Request failed: ${response.status}`)
  }
  return response.json()
}

export default function App() {
  const [backendStatus, setBackendStatus] = useState<BackendStatus>('checking')
  const [token, setToken] = useState<string | null>(() =>
    localStorage.getItem('rag-token'),
  )
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login')
  const [username, setUsername] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [authError, setAuthError] = useState('')
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadMessage, setUploadMessage] = useState('')
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<RetrievedChunk[]>([])
  const [queryError, setQueryError] = useState('')
  const [queryRan, setQueryRan] = useState(false)

  const checkBackend = useCallback(async () => {
    try {
      const data = (await requestJson('/health', null)) as { status: string }
      setBackendStatus(data.status === 'ok' ? 'ok' : 'down')
    } catch {
      setBackendStatus('down')
    }
  }, [])

  const loadDocuments = useCallback(async () => {
    if (!token) {
      setDocuments([])
      return
    }
    try {
      const data = (await requestJson('/documents', token)) as DocumentItem[]
      setDocuments(data)
    } catch {
      // A failed list (e.g. expired token) logs the user out.
      setToken(null)
      localStorage.removeItem('rag-token')
    }
  }, [token])

  useEffect(() => {
    void checkBackend()
  }, [checkBackend])

  useEffect(() => {
    void loadDocuments()
  }, [loadDocuments])

  async function handleAuth(event: React.FormEvent) {
    event.preventDefault()
    setAuthError('')
    try {
      if (authMode === 'register') {
        await requestJson('/auth/register', null, {
          method: 'POST',
          body: JSON.stringify({ username, email, password }),
        })
      }
      const data = (await requestJson('/auth/login', null, {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({ username, password }),
      })) as { access_token: string }
      setToken(data.access_token)
      localStorage.setItem('rag-token', data.access_token)
      setPassword('')
    } catch (error) {
      setAuthError(getErrorMessage(error))
    }
  }

  function handleLogout() {
    setToken(null)
    localStorage.removeItem('rag-token')
    setDocuments([])
    setResults([])
    setQueryRan(false)
  }

  async function handleUpload(event: React.FormEvent) {
    event.preventDefault()
    if (!uploadFile || !token) return
    setUploadMessage('')
    const form = new FormData()
    form.append('file', uploadFile)
    try {
      await requestJson('/documents/upload', token, {
        method: 'POST',
        body: form,
      })
      setUploadMessage(`Uploaded ${uploadFile.name}. Processing started.`)
      setUploadFile(null)
      await loadDocuments()
    } catch (error) {
      setUploadMessage(getErrorMessage(error))
    }
  }

  async function handleReprocess(documentId: number) {
    if (!token) return
    try {
      await requestJson(`/documents/${documentId}/reprocess`, token, {
        method: 'POST',
      })
      setUploadMessage('Reprocessing started.')
      await loadDocuments()
    } catch (error) {
      setUploadMessage(getErrorMessage(error))
    }
  }

  async function handleSearch(event: React.FormEvent) {
    event.preventDefault()
    if (!query.trim() || !token) return
    setQueryError('')
    try {
      const data = (await requestJson('/query', token, {
        method: 'POST',
        body: JSON.stringify({ query: query.trim(), top_k: 5 }),
      })) as { results: RetrievedChunk[] }
      setResults(data.results)
      setQueryRan(true)
    } catch (error) {
      setQueryError(getErrorMessage(error))
      setQueryRan(false)
    }
  }

  return (
    <div className="app">
      <header>
        <h1>RAG Document Assistant</h1>
        <span
          className={`status status-${backendStatus}`}
          title="Backend status from GET /health"
        >
          {backendStatus === 'ok'
            ? 'Backend online'
            : backendStatus === 'down'
              ? 'Backend offline'
              : 'Checking backend...'}
        </span>
      </header>

      {!token ? (
        <section className="card">
          <h2>{authMode === 'login' ? 'Log in' : 'Create an account'}</h2>
          <form onSubmit={handleAuth}>
            <label>
              Username
              <input
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                required
              />
            </label>
            {authMode === 'register' && (
              <label>
                Email
                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  required
                />
              </label>
            )}
            <label>
              Password
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
              />
            </label>
            {authError && <p className="error">{authError}</p>}
            <button type="submit">
              {authMode === 'login' ? 'Log in' : 'Register'}
            </button>
          </form>
          <button
            type="button"
            className="link-button"
            onClick={() =>
              setAuthMode(authMode === 'login' ? 'register' : 'login')
            }
          >
            {authMode === 'login'
              ? 'No account yet? Register'
              : 'Already have an account? Log in'}
          </button>
        </section>
      ) : (
        <>
          <div className="toolbar">
            <span>Signed in as {username || 'user'}</span>
            <button type="button" onClick={handleLogout}>
              Log out
            </button>
          </div>

          <section className="card">
            <h2>Upload a document</h2>
            <form onSubmit={handleUpload}>
              <input
                type="file"
                accept=".txt,.md,.pdf,.docx"
                onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                required
              />
              <button type="submit">Upload</button>
            </form>
            <p>.txt, .md, .pdf, or .docx — up to 10 MB.</p>
            {uploadMessage && <p>{uploadMessage}</p>}
          </section>

          <section className="card">
            <h2>Your documents</h2>
            {documents.length === 0 ? (
              <p>No documents yet. Upload one above.</p>
            ) : (
              <ul>
                {documents.map((doc) => (
                  <li key={doc.id}>
                    <strong>{doc.filename}</strong> — {doc.status}
                    {doc.error_message && (
                      <span className="error"> ({doc.error_message})</span>
                    )}
                    {doc.status === 'failed' && (
                      <button
                        type="button"
                        onClick={() => void handleReprocess(doc.id)}
                      >
                        Retry
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            )}
            <button type="button" onClick={() => void loadDocuments()}>
              Refresh
            </button>
          </section>

          <section className="card">
            <h2>Semantic search</h2>
            <form onSubmit={handleSearch}>
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask about your documents..."
                required
              />
              <button type="submit">Search</button>
            </form>
            {queryError && <p className="error">{queryError}</p>}
            {queryRan && results.length === 0 && (
              <p>No matching chunks found.</p>
            )}
            <ul>
              {results.map((chunk) => (
                <li key={`${chunk.document_id}-${chunk.chunk_index}`}>
                  <strong>
                    {chunk.filename} (score {chunk.score.toFixed(3)})
                  </strong>
                  <p>{chunk.content}</p>
                </li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  )
}

export async function classifyImage(file: File) {
  const apiBase = (import.meta.env.VITE_API_URL ?? '').replace(/\/$/, '')
  const formData = new FormData()

  formData.append('file', file)

  // In local development, Vite proxies /api/* to the FastAPI server.
  // In production, VITE_API_URL can point directly at the deployed API.
  const endpoint = apiBase ? `${apiBase}/predict` : '/api/predict'
  const response = await fetch(endpoint, {
    method: 'POST',
    body: formData,
  })

  if (!response.ok) {
    throw new Error('Prediction request failed')
  }

  return response.json()
}

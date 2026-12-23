export async function classifyImage(file: File) {
  const apiBase = (import.meta.env.VITE_API_URL ?? '').replace(/\/$/, '')
  const formData = new FormData()

  formData.append('file', file)

  const response = await fetch(`${apiBase}/predict`, {
    method: 'POST',
    body: formData,
  })

  if (!response.ok) {
    throw new Error('Prediction request failed')
  }

  return response.json()
}

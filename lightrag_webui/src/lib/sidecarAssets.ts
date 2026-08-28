import { backendBaseUrl } from '@/lib/constants'
import { useSettingsStore } from '@/stores/settings'

/** Build the API URL for a sidecar drawing asset (metadata only — use fetch for auth). */
export function buildSidecarAssetUrl(docId: string, imId: string): string {
  const params = new URLSearchParams({
    doc_id: docId,
    im_id: imId,
  })
  return `${backendBaseUrl}/documents/sidecar/assets?${params.toString()}`
}

/** Headers for authenticated asset fetches (img tags cannot send these). */
export function sidecarAssetAuthHeaders(): Record<string, string> {
  const headers: Record<string, string> = {}
  const token = localStorage.getItem('LIGHTRAG-API-TOKEN')
  const apiKey = useSettingsStore.getState().apiKey
  if (token) {
    headers.Authorization = `Bearer ${token}`
  }
  if (apiKey) {
    headers['X-API-Key'] = apiKey
  }
  return headers
}

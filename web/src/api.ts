export type Vec3 = { x: number; y: number; z: number }
export type Point2D = { x: number; y: number }
export type ResidueRef = { chain: string; residue_number: number; insertion_code: string }
export type SecondaryStructureCode = 'C' | 'H' | 'E' | 'U'
export type SecondaryStructureLabel = 0 | 1 | 2 | 3

export type CameraState = {
  position: Vec3
  target: Vec3
  up: Vec3
  fov_deg: number
  viewport_width: number
  viewport_height: number
  projection: 'perspective' | 'orthographic'
}

export type Job = {
  id: string
  status: 'queued' | 'stage1' | 'stage2' | 'refold' | 'completed' | 'failed'
  progress: number
  message: string
  result_url?: string | null
  error?: string | null
  refold_url?: string | null
  refold_metrics_url?: string | null
  refold_archive_url?: string | null
  refold_summary?: {
    scTM: number | null; scRMSD: number | null; scTM_mask: number | null
    pLDDT: number | null; passes_scTM: boolean; num_designs: number; sequence: string
  } | null
}

export type JobRequest = {
  pdb_text: string
  left_anchor: ResidueRef
  right_anchor: ResidueRef
  generated_residue_count: number
  generated_sse?: SecondaryStructureLabel[]
  refold?: { enabled: boolean; num_designs: number; sampling_temp: number }
  sketch_points: Point2D[]
  camera: CameraState
}

const API_ROOT = (import.meta.env.VITE_API_ROOT ?? 'http://127.0.0.1:8001').replace(/\/+$/, '')

export type Capabilities = { max_residues: number; missing: string[]; refold_files_present: boolean }

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message) }
}

export async function getCapabilities(): Promise<Capabilities> {
  return json(await fetch(artifactUrl('/api/capabilities'), { signal: AbortSignal.timeout(5000) }))
}

export function artifactUrl(path: string): string { return `${API_ROOT}${path}` }

async function json<T>(response: Response): Promise<T> {
  if (response.ok) return response.json() as Promise<T>
  const body = await response.json().catch(() => null)
  const detail = body?.detail
  const message = Array.isArray(detail)
    ? detail.map((item) => `${item.loc?.[item.loc.length - 1] ?? 'request'}: ${item.msg ?? 'invalid value'}`).join('; ')
    : typeof detail === 'string' ? detail : `Request failed (${response.status})`
  throw new ApiError(message, response.status)
}

export async function createJob(request: JobRequest): Promise<Job> {
  return json<Job>(await fetch(`${API_ROOT}/api/jobs`, {
    method: 'POST',
    signal: AbortSignal.timeout(30000),
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  }))
}

export async function getJob(id: string): Promise<Job> {
  return json<Job>(await fetch(`${API_ROOT}/api/jobs/${id}`, { signal: AbortSignal.timeout(10000) }))
}

export async function fetchResult(job: Job): Promise<string> {
  if (!job.result_url) throw new Error('Result is not ready')
  const response = await fetch(artifactUrl(job.result_url), { signal: AbortSignal.timeout(15000) })
  if (!response.ok) throw new Error('Unable to download Stage 2 result')
  return response.text()
}

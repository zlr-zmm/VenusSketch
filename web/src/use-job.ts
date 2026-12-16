import { useEffect, useRef, useState } from 'react'
import { ApiError, createJob, fetchResult, getJob, type Job, type JobRequest } from './api'

// One submission at a time. Only idempotent reads are retried.
export function useJob() {
  const [job, setJob] = useState<Job | null>(null)
  const [result, setResult] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const [warning, setWarning] = useState('')
  const [paused, setPaused] = useState(false)
  const submitting = useRef(false)
  const ongoing = !!job && job.status !== 'completed' && job.status !== 'failed'
  const busy = ongoing || pending

  function reset() {
    setJob(null)
    setResult(null)
    setWarning('')
    setPaused(false)
  }

  async function submit(request: JobRequest) {
    if (submitting.current || busy) return
    submitting.current = true
    reset()
    setPending(true)
    try {
      setJob(await createJob(request))
    } catch (error) {
      setWarning(error instanceof ApiError ? error.message : 'No response from the API. Check the server before submitting again.')
    } finally {
      submitting.current = false
      setPending(false)
    }
  }

  useEffect(() => {
    if (!job || !ongoing || paused) return
    let active = true
    let failures = 0
    const id = job.id
    async function poll() {
      try {
        const next = await getJob(id)
        if (!active) return
        setWarning('')
        setJob(next)
      } catch (error) {
        if (!active) return
        if (error instanceof ApiError && error.status === 404) {
          setWarning('Job no longer found. The server may have restarted. Check the saved job directory.')
          setPaused(true)
        } else if (++failures >= 3) {
          setWarning('Status updates paused. The server may still be processing this job.')
          setPaused(true)
        } else {
          setWarning('Connection interrupted. Retrying…')
          timer = window.setTimeout(poll, 1000 * failures)
        }
      }
    }
    let timer = window.setTimeout(poll, 1000)
    return () => { active = false; window.clearTimeout(timer) }
  }, [job, ongoing, paused])

  useEffect(() => {
    if (!job?.result_url || ongoing) return
    let active = true
    void fetchResult(job).then(text => {
      if (active) setResult(text)
    }).catch(() => {
      if (active) setWarning('Preview unavailable. Try the PDB download below.')
    })
    return () => { active = false }
  }, [job, ongoing])

  return { job, result, busy, warning, paused, reset, submit, resume: () => { setWarning(''); setPaused(false) } }
}

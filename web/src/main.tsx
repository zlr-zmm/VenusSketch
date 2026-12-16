import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  artifactUrl, getCapabilities, type Capabilities, type Job, type Point2D,
  type ResidueRef, type SecondaryStructureCode, type SecondaryStructureLabel,
} from './api'
import type { HoveredResidue, MolViewerHandle, ViewerState, ViewerVisual } from './mol-viewer'
import { SketchCanvas } from './sketch-canvas'
import { parsePdb, residueId, resultVisual, visiblePdb } from './structure'
import { useJob } from './use-job'
import './styles.css'

const MolViewer = lazy(() => import('./mol-viewer').then(({ MolViewer }) => ({ default: MolViewer })))
const sseLabel: Record<SecondaryStructureCode, SecondaryStructureLabel> = { C: 0, H: 1, E: 2, U: 3 }
type Source = ReturnType<typeof parsePdb> & { text: string; name: string }
type Capture = ReturnType<MolViewerHandle['capture']>

function Results({ job }: { job: Job }) {
  const summary = job.refold_summary
  return <section className="downloads">
    <h2>Downloads</h2>
    {job.result_url && <a className="primary" href={artifactUrl(job.result_url)}>Download Stage 2 PDB</a>}
    <small>The edited segment contains Cα atoms only. Residues are renumbered from 1.</small>
    {summary && <>
      <h3>Best of {summary.num_designs} by full-chain scTM</h3>
      <dl>
        <dt>Full-chain scTM</dt><dd>{summary.scTM?.toFixed(3) ?? 'N/A'}</dd>
        <dt>Full-chain scRMSD</dt><dd>{summary.scRMSD == null ? 'N/A' : summary.scRMSD.toFixed(2) + ' Å'}</dd>
        <dt>Edited-region scTM</dt><dd>{summary.scTM_mask?.toFixed(3) ?? 'N/A'}</dd>
        <dt>pLDDT</dt><dd>{summary.pLDDT?.toFixed(1) ?? 'N/A'}</dd>
      </dl>
      <small>All scores describe one computational prediction. They do not establish experimental function.</small>
    </>}
    {job.refold_url && <a href={artifactUrl(job.refold_url)}>Full-atom refold PDB</a>}
    {job.refold_metrics_url && <a href={artifactUrl(job.refold_metrics_url)}>Refold metrics (JSON)</a>}
    {job.refold_archive_url && <a href={artifactUrl(job.refold_archive_url)}>Sequences and refolds (ZIP)</a>}
  </section>
}

function App() {
  const viewer = useRef<MolViewerHandle>(null)
  const file = useRef<HTMLInputElement>(null)
  const [source, setSource] = useState<Source | null>(null)
  const [reading, setReading] = useState(false)
  const [startId, setStartId] = useState('')
  const [endId, setEndId] = useState('')
  const [length, setLength] = useState('')
  const [sse, setSse] = useState('')
  const [capture, setCapture] = useState<Capture>(null)
  const [points, setPoints] = useState<Point2D[]>([])
  const [refold, setRefold] = useState(false)
  const [designs, setDesigns] = useState('4')
  const [viewerState, setViewerState] = useState<ViewerState>('starting')
  const [hover, setHover] = useState<HoveredResidue | null>(null)
  const [error, setError] = useState('')
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null)
  const [checking, setChecking] = useState(true)
  const run = useJob()
  const { job, result } = run
  const busy = reading || run.busy
  const finished = !!job?.result_url && !run.busy
  const residues = source?.residues ?? []
  const startIndex = residues.findIndex(r => residueId(r) === startId)
  const endIndex = residues.findIndex(r => residueId(r) === endId)
  const lower = Math.min(startIndex, endIndex)
  const upper = Math.max(startIndex, endIndex)
  const reverse = startIndex > endIndex
  const paired = lower >= 0 && lower !== upper
  const fixed = residues.length - (upper - lower - 1)
  const limit = capabilities?.max_residues
  const maxCount = limit === undefined ? undefined : limit - fixed
  const count = Number(length)
  const validCount = Number.isInteger(count) && count > 0 && (maxCount === undefined || count <= maxCount)
  const validSse = !sse || (sse.length === count && /^[CHEU]+$/.test(sse))
  const useRefold = refold && !!capabilities?.refold_files_present
  const validDesigns = !useRefold || (Number.isInteger(+designs) && +designs >= 1 && +designs <= 32)
  const ready = paired && validCount && validSse && validDesigns
  const canSubmit = ready && !busy && !!capture && points.length > 1 && points.length <= 10000
    && capabilities?.missing.length === 0 && !checking && !finished
  const viewerPdb = useMemo(() => result ?? (source ? visiblePdb(source, lower, upper) : null),
    [source, lower, upper, result])
  const visual: ViewerVisual = result
    ? resultVisual(residues[0].chain, lower, count, reverse)
    : { mode: 'input', start: residues[startIndex], end: residues[endIndex] }

  async function checkServer() {
    setChecking(true)
    try {
      setCapabilities(await getCapabilities())
    } catch {
      setCapabilities(null)
    } finally {
      setChecking(false)
    }
  }
  useEffect(() => { void checkServer() }, [])

  function unlock() {
    setCapture(null)
    setPoints([])
    setError('')
    run.reset()
  }

  function resetAnchors() {
    unlock()
    setStartId('')
    setEndId('')
    setLength('')
    setSse('')
  }

  async function upload(input?: File) {
    if (!input || busy) return
    setReading(true)
    try {
      if (input.size > 10_000_000) throw new Error('Choose a file smaller than 10 MB.')
      const text = await input.text()
      const parsed = parsePdb(text)
      resetAnchors()
      setSource({ ...parsed, text, name: input.name })
      setRefold(false)
      setDesigns('4')
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not read the selected file.')
    } finally {
      setReading(false)
    }
  }

  function setAnchor(which: 'start' | 'end', value: string) {
    unlock()
    if (which === 'start') setStartId(value.trim())
    else setEndId(value.trim())
  }

  function selectResidue(residue: ResidueRef) {
    if (busy || finished || capture || viewerState !== 'ready' || !residues.some(r => residueId(r) === residueId(residue))) return
    const id = residueId(residue)
    if (startIndex < 0) setAnchor('start', id)
    else if (endIndex < 0) {
      if (id === startId) setAnchor('start', '')
      else setAnchor('end', id)
    }
  }

  function lockView() {
    try {
      const image = viewer.current?.capture()
      if (!image) throw new Error('Wait for the 3D view to finish loading.')
      if (image.camera.projection !== 'perspective') throw new Error('Switch the Mol* camera to Perspective before locking.')
      setCapture(image)
      setError('')
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not capture the view.')
    }
  }

  function submit() {
    if (!canSubmit || !source || !capture) return
    const labels = Array.from(sse, code => sseLabel[code as SecondaryStructureCode])
    setError('')
    void run.submit({
      pdb_text: source.text, left_anchor: residues[lower], right_anchor: residues[upper],
      generated_residue_count: count, generated_sse: sse ? (reverse ? labels.reverse() : labels) : undefined,
      sketch_points: reverse ? [...points].reverse() : points, camera: capture.camera,
      refold: { enabled: useRefold, num_designs: useRefold ? +designs : 4, sampling_temp: 0.1 },
    })
  }

  const unavailable = !capabilities || capabilities.missing.length > 0
  const startInvalid = !!startId && startIndex < 0
  const endInvalid = !!endId && endIndex < 0
  const duplicate = startIndex >= 0 && startIndex === endIndex
  const frozen = capture && !result
  const stateLabel = checking ? 'Checking API' : !capabilities ? 'API offline' : unavailable ? 'Viewer only' : 'API connected'

  return <main>
    <header>
      <div className="brand">
        <img src="/mark.svg" alt="" width="40" height="40"/>
        <div><h1>VenusSketch</h1><p>Sketch-conditioned protein backbone redesign</p></div>
      </div>
      <button className={'connection ' + (unavailable ? 'offline' : '')} onClick={checkServer} disabled={checking || busy}
        title="Recheck local API and model files">{stateLabel} <span aria-hidden="true">↻</span></button>
    </header>
    {!checking && unavailable && <p className="banner" role="status">
      {capabilities ? 'Missing ' + capabilities.missing.join(', ') + '.' : 'Cannot reach the local API.'}
      {' '}You can still inspect a structure and sketch locally.
    </p>}
    <input hidden type="file" ref={file} accept=".pdb,.ent" aria-label="Select PDB file" disabled={busy}
      onChange={event => { void upload(event.target.files?.[0]); event.target.value = '' }} />
    {error && <p className="alert" role="alert">{error}</p>}
    <div className="workspace">
      <section className="stage" aria-label="Protein structure viewer"
        onDragOver={event => event.preventDefault()}
        onDropCapture={event => { event.preventDefault(); event.stopPropagation(); void upload(event.dataTransfer.files[0]) }}>
        <div className="view-head">
          <h2>{result ? 'Stage 2 result' : frozen ? 'Locked view' : 'Structure viewer'}</h2>
          <span>{result ? 'Cα composite' : frozen ? 'Sketch mode' : 'Mol* · 3D'}</span>
        </div>
        <div className="viewer-stack" style={frozen ? {
          aspectRatio: String(capture.camera.viewport_width / capture.camera.viewport_height), minHeight: 0, maxHeight: 'none',
        } : undefined}>
          {!source ? <div className="empty">
            <svg viewBox="0 0 210 98" width="210" aria-hidden="true">
              <path d="M14 67Q35 95 48 56C62 9 84 10 96 36S132 89 151 50Q167 16 197 28" fill="none" stroke="#9eb2bd" strokeWidth="9" strokeLinecap="round"/>
              <path d="M48 56C73 103 112 -13 151 50" fill="none" stroke="#116b70" strokeWidth="3" strokeDasharray="4 6" strokeLinecap="round"/>
              <circle cx="48" cy="56" r="8" fill="#158354" stroke="white" strokeWidth="3"/>
              <circle cx="151" cy="50" r="8" fill="#8051cc" stroke="white" strokeWidth="3"/>
            </svg>
            <h2>Open a protein structure</h2>
            <p>Drop a single-chain PDB here or select a local file.</p>
            <button className="primary" onClick={() => file.current?.click()} disabled={busy}>{reading ? 'Reading…' : 'Select PDB file'}</button>
            <small>.pdb or .ent · up to 10 MB</small>
          </div> : <>
            <Suspense fallback={null}>
              <MolViewer ref={viewer} pdbText={viewerPdb} onResidueClick={selectResidue} onResidueHover={setHover}
                onStateChange={setViewerState} visual={visual} />
            </Suspense>
            {!frozen && (viewerState === 'starting' || viewerState === 'loading') &&
              <div className="overlay" role="status">{viewerState === 'starting' ? 'Preparing 3D viewer…' : 'Rendering structure…'}</div>}
            {frozen && <>
              <img className="frozen-view" src={capture.screenshot} alt="Locked Mol* view"/>
              <SketchCanvas enabled={!busy && !finished} points={points} onChange={setPoints}
                width={capture.camera.viewport_width} height={capture.camera.viewport_height} />
            </>}
            {!frozen && hover && <div className="residue-hover">
              <strong>{hover.residueName} {hover.residue.chain} · {residueId(hover.residue)}</strong>
              <span>{hover.atomName} · {hover.position.x.toFixed(1)}, {hover.position.y.toFixed(1)}, {hover.position.z.toFixed(1)} Å</span>
            </div>}
          </>}
        </div>
        <div className="view-foot">
          {!source ? <small>Files stay in your browser until you run inference.</small> : result ?
            <div className="legend"><span>Scaffold</span><span className="start">Start</span><span className="end">End</span><span className="edited">Edited</span></div>
            : frozen ? <>
              <small>Draw from <b className="start">Start</b> to <b className="end">End</b> in one stroke.</small>
              <div className="row">
                <button className="link" disabled={points.length < 2 || busy} onClick={() => setPoints(points.slice(0, -12))}>Undo</button>
                <button className="link" disabled={!points.length || busy} onClick={() => setPoints([])}>Clear</button>
              </div>
            </> : <small>Drag to rotate · Scroll to zoom · Click a residue to select it</small>}
        </div>
      </section>
      <aside aria-label="Design parameters">
        {!source ? <section className="guide">
          <h2>How it works</h2>
          <ol>
            <li><h3>Choose two anchors</h3><p>Select residues in the 3D view or enter their PDB identifiers.</p></li>
            <li><h3>Set the length</h3><p>Choose how many residues to place between the anchors.</p></li>
            <li><h3>Sketch the path</h3><p>Lock the view and draw a single stroke from start to end.</p></li>
            <li><h3>Inspect the result</h3><p>Review the edited region in 3D and download the composite PDB.</p></li>
          </ol>
        </section> : <>
          <section className="file-info">
            <div><h3>{source.name}</h3><small>Chain {residues[0].chain} · {residues.length} Cα residues</small></div>
            <button className="link" disabled={busy} onClick={() => file.current?.click()}>Replace</button>
          </section>
          {(job || run.warning || run.busy) && <section className="status" role="status">
            <h3>{!job ? run.busy ? 'Submitting…' : 'Submission failed' : job.status === 'failed' && job.result_url ? 'Refold failed' : job.status}</h3>
            {job && <>
              <small>Job <code>{job.id}</code></small>
              {run.busy && <progress max="100" value={job.progress} aria-label="Job progress"/>}
              <p className={job.error ? 'danger' : ''}>{job.error || job.message}</p>
            </>}
            {run.warning && <p className="danger">{run.warning}</p>}
            {run.paused && <div className="row">
              <button className="secondary" onClick={run.resume}>Retry status</button>
              <button className="link" onClick={run.reset}>Stop tracking</button>
            </div>}
          </section>}
          {job?.result_url && <Results job={job}/>}
          {finished ? <button className="secondary return" onClick={unlock}>Return to input structure</button> :
          <fieldset disabled={busy}>
            <section>
              <div className="row">
                <h2>Anchor residues</h2>
                {(startId || endId) && <button className="link" onClick={resetAnchors}>Reset</button>}
              </div>
              <small>Click in the viewer or enter PDB numbers with any insertion code.</small>
              <div className="columns">
                <label><span className="start">Start</span>
                  <input id="start-index" value={startId} aria-invalid={startInvalid || duplicate} placeholder={residueId(residues[0])}
                    onChange={e => setAnchor('start', e.target.value)}/></label>
                <label><span className="end">End</span>
                  <input id="end-index" value={endId} aria-invalid={endInvalid || duplicate} placeholder={residueId(residues[residues.length - 1])}
                    onChange={e => setAnchor('end', e.target.value)}/></label>
              </div>
              {(startInvalid || endInvalid || duplicate) && <small className="danger" role="alert">
                {duplicate ? 'Select two different residues.' : 'Residue not found. Check the number and insertion code.'}</small>}
            </section>
            {paired && <>
              <section>
                <h2>Generation constraints</h2>
                <label>Residue count
                  <input id="count" type="number" min="1" step="1" max={maxCount} value={length}
                    aria-invalid={!!length && !validCount} placeholder="New segment length" onChange={e => { run.reset(); setLength(e.target.value) }}/>
                </label>
                {maxCount !== undefined && maxCount < 1 ?
                  <small className="danger">The scaffold alone reaches the {limit}-residue limit.</small> :
                  <small className={length && !validCount ? 'danger' : ''}>{fixed} fixed residues · {maxCount === undefined ? 'Enter a positive whole number' : 'Enter 1–' + maxCount + ' new residues'}</small>}
                <label><span>Secondary structure <em>Optional</em></span>
                  <input id="sse" value={sse} aria-invalid={!validSse} disabled={!validCount} maxLength={limit}
                    placeholder="C / H / E / U" onChange={e => { run.reset(); setSse(e.target.value.toUpperCase().replace(/\s/g, '')) }}/>
                </label>
                <small className={validSse ? '' : 'danger'}>{sse ? (validSse ? 'Labels follow start to end.' : 'Enter exactly ' + count + ' labels from C, H, E or U.') : 'Leave blank to use predicted labels.'}</small>
                <label className="check"><input id="refold-enabled" type="checkbox" checked={useRefold}
                  disabled={!capabilities?.refold_files_present} onChange={e => { run.reset(); setRefold(e.target.checked) }}/> ProteinMPNN + ESMFold refold</label>
                {!capabilities?.refold_files_present && <small>Optional refold files unavailable.</small>}
                {useRefold && <label>Sequences per backbone (1–32)
                  <input id="refold-designs" type="number" min="1" max="32" step="1" value={designs} aria-invalid={!validDesigns}
                    onChange={e => { run.reset(); setDesigns(e.target.value) }}/>
                </label>}
              </section>
              <section>
                {capture ? <>
                  <button className="secondary" onClick={unlock}>Adjust view</button>
                  <button className="primary" disabled={!canSubmit} onClick={submit}>{run.busy ? 'Running…' : 'Run inference'}</button>
                  {points.length > 10000 && <small className="danger">Stroke too long. Clear and redraw a shorter path.</small>}
                  {!points.length && <small>Draw one continuous path on the locked view.</small>}
                </> : <button className="primary" disabled={!ready || viewerState !== 'ready'} onClick={lockView}>Lock view</button>}
              </section>
            </>}
          </fieldset>}
        </>}
      </aside>
    </div>
  </main>
}

createRoot(document.getElementById('root')!).render(<App />)

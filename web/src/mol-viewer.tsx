import { forwardRef, useEffect, useEffectEvent, useImperativeHandle, useRef, useState } from 'react'
import { createPluginUI } from 'molstar/lib/mol-plugin-ui'
import { createRoot, type Root } from 'react-dom/client'
import type { PluginUIContext } from 'molstar/lib/mol-plugin-ui/context'
import { DefaultPluginUISpec } from 'molstar/lib/mol-plugin-ui/spec'
import { PluginBehaviors } from 'molstar/lib/mol-plugin/behavior'
import { PluginConfig } from 'molstar/lib/mol-plugin/config'
import { StructureElement } from 'molstar/lib/mol-model/structure'
import { MolScriptBuilder as MS } from 'molstar/lib/mol-script/language/builder'
import { Vec3 } from 'molstar/lib/mol-math/linear-algebra'
import { Color } from 'molstar/lib/mol-util/color'
import 'molstar/lib/mol-plugin-ui/skin/light.scss'

import type { CameraState, ResidueRef } from './api'

export type MolViewerHandle = {
  capture: () => { screenshot: string; camera: CameraState } | null
}

export type ViewerVisual = {
  mode: 'input' | 'result'
  start?: ResidueRef
  end?: ResidueRef
  generated?: ResidueRef[]
}

export type ViewerState = 'starting' | 'loading' | 'ready' | 'error'

export type HoveredResidue = {
  residue: ResidueRef
  residueName: string
  atomName: string
  position: { x: number; y: number; z: number }
}

type Props = {
  pdbText: string | null
  onResidueClick: (residue: ResidueRef) => void
  onResidueHover: (residue: HoveredResidue | null) => void
  onStateChange: (state: ViewerState) => void
  visual?: ViewerVisual
}

const colors = {
  fixed: 0x78909c,
  start: 0x27a86b,
  end: 0x8258d5,
  designed: 0xd94b3d,
}

function toVec3(value: ArrayLike<number>) {
  return { x: value[0], y: value[1], z: value[2] }
}

function screenshot(canvas: HTMLCanvasElement, width: number, height: number): string {
  if (canvas.width === width && canvas.height === height) return canvas.toDataURL('image/png')
  const image = document.createElement('canvas')
  image.width = width
  image.height = height
  const context = image.getContext('2d')
  if (!context) return canvas.toDataURL('image/png')
  context.drawImage(canvas, 0, 0, width, height)
  return image.toDataURL('image/png')
}

function residueSelection(residues: ResidueRef[]) {
  return MS.struct.combinator.merge(residues.map((residue) => MS.struct.generator.atomGroups({
    'chain-test': MS.core.rel.eq([MS.ammp('auth_asym_id'), residue.chain === '_' ? 'A' : residue.chain]),
    'residue-test': MS.core.logic.and([
      MS.core.rel.eq([MS.ammp('auth_seq_id'), residue.residue_number]),
      MS.core.rel.eq([MS.ammp('pdbx_PDB_ins_code'), residue.insertion_code]),
    ]),
  })))
}

export const MolViewer = forwardRef<MolViewerHandle, Props>(function MolViewer({ pdbText, onResidueClick, onResidueHover, onStateChange, visual }, ref) {
  const target = useRef<HTMLDivElement>(null)
  const plugin = useRef<PluginUIContext | null>(null)
  const select = useEffectEvent(onResidueClick)
  const [error, setError] = useState<string | null>(null)
  const pdbRef = useRef<string | null>(pdbText)
  const visualRef = useRef<ViewerVisual | undefined>(visual)
  const loadPdb = useRef<() => void>(() => {})
  pdbRef.current = pdbText
  visualRef.current = visual
  const visualKey = JSON.stringify(visual)

  useEffect(() => {
    let disposed = false
    let root: Root | undefined
    let generation = 0
    let loading = Promise.resolve()
    async function addColoredResidues(structure: any, residues: ResidueRef[], key: string, color: number) {
      if (!residues.length || !plugin.current) return
      const component = await plugin.current.builders.structure.tryCreateComponentFromExpression(
        structure, residueSelection(residues), key,
      )
      if (!component || disposed || !plugin.current) return
      await plugin.current.builders.structure.representation.addRepresentation(component, {
        type: key === 'venus-designed' ? 'cartoon' : 'spacefill', typeParams: { sizeFactor: 0.55 }, color: 'uniform', colorParams: { value: color },
      })
    }

    async function create() {
      if (!target.current || disposed) return
      try {
        onStateChange('starting')
        setError(null)
        const spec = DefaultPluginUISpec()
        spec.components = { ...spec.components, disableDragOverlay: true }
        spec.layout = {
          initial: {
            ...spec.layout?.initial,
            isExpanded: false,
            showControls: false,
          },
        }
        spec.canvas3d = {
          ...spec.canvas3d,
          renderer: {
            ...spec.canvas3d?.renderer,
            backgroundColor: Color(0xf1f7fb),
          },
        }
        spec.config = [
          ...(spec.config ?? []),
          [PluginConfig.General.AllowMajorPerformanceCaveat, true],
          [PluginConfig.Viewport.ShowControls, false],
          [PluginConfig.Viewport.ShowSelectionMode, false],
          [PluginConfig.Viewport.ShowExpand, false],
          [PluginConfig.Viewport.ShowReset, true],
          [PluginConfig.Viewport.ShowScreenshotControls, true],
          [PluginConfig.Viewport.ShowSettings, true],
          [PluginConfig.Viewport.ShowIllumination, true],
        ]
        spec.behaviors = spec.behaviors.filter(({ transformer }) =>
          transformer !== PluginBehaviors.Representation.FocusLoci &&
          transformer !== PluginBehaviors.Camera.FocusLoci,
        )
        const ctx = await createPluginUI({
          target: target.current, spec,
          render: (component, container) => {
            if (disposed) return
            root = createRoot(container)
            root.render(component)
          },
        })
        if (disposed) { ctx.dispose(); return }
        plugin.current = ctx
        if (!ctx.canvas3d) throw new Error('WebGL is unavailable')
        const render = async (text: string, currentVisual: ViewerVisual | undefined) => {
          await ctx.clear()
          const data = await ctx.builders.data.rawData({ data: text, label: 'Venus content' })
          const trajectory = await ctx.builders.structure.parseTrajectory(data, 'pdb')
          const model = await ctx.builders.structure.createModel(trajectory)
          const structure = await ctx.builders.structure.createStructure(model)
          const polymer = await ctx.builders.structure.tryCreateComponentStatic(structure, 'polymer')
          if (!polymer) throw new Error('No visible polymer component in this file')
          await ctx.builders.structure.representation.addRepresentation(polymer, {
            type: 'cartoon', color: 'uniform', colorParams: { value: colors.fixed },
          })
          if (currentVisual?.start) await addColoredResidues(structure, [currentVisual.start], 'venus-start', colors.start)
          if (currentVisual?.end) await addColoredResidues(structure, [currentVisual.end], 'venus-end', colors.end)
          if (currentVisual?.mode === 'result' && currentVisual.generated) {
            await addColoredResidues(structure, currentVisual.generated, 'venus-designed', colors.designed)
          }
          ctx.canvas3d?.requestCameraReset({ durationMs: 0 })
          ctx.canvas3d?.commit(true)
          await new Promise<void>(resolve => requestAnimationFrame(() => resolve()))
        }
        // Mol* mutates one shared scene. Finish a running load before replacing it.
        loadPdb.current = () => {
          const text = pdbRef.current
          const currentVisual = visualRef.current
          const version = ++generation
          if (!text || disposed) return
          onStateChange('loading')
          setError(null)
          onResidueHover(null)
          loading = loading.then(async () => {
            if (disposed || version !== generation) return
            await render(text, currentVisual)
            if (!disposed && version === generation) onStateChange('ready')
          }).catch(caught => {
            if (disposed || version !== generation) return
            console.error('Unable to render structure', caught)
            onStateChange('error')
            setError('Could not display this structure. Try another file.')
          })
        }
        loadPdb.current()
        plugin.current.behaviors.interaction.click.subscribe(({ current }: any) => {
          if (!StructureElement.Loci.is(current.loci)) return
          const location = StructureElement.Loci.getFirstLocation(current.loci)
          if (!location || location.unit.kind !== 0) return
          const { unit } = location
          const element = location.element
          const hierarchy = unit.model.atomicHierarchy
          const residueIndex = hierarchy.residueAtomSegments.index[element]
          const chainIndex = hierarchy.chainAtomSegments.index[element]
          const chain = hierarchy.chains.auth_asym_id.value(chainIndex) || '_'
          const sequenceNumber = hierarchy.residues.auth_seq_id.value(residueIndex)
          const insertion = hierarchy.residues.pdbx_PDB_ins_code.value(residueIndex) || ''
          select({ chain, residue_number: sequenceNumber, insertion_code: insertion.trim() })
        })
        plugin.current.behaviors.interaction.hover.subscribe(({ current }: any) => {
          if (!StructureElement.Loci.is(current.loci)) {
            onResidueHover(null)
            return
          }
          const location = StructureElement.Loci.getFirstLocation(current.loci)
          if (!location || location.unit.kind !== 0) {
            onResidueHover(null)
            return
          }
          const { unit } = location
          const hierarchy = unit.model.atomicHierarchy
          const residueIndex = hierarchy.residueAtomSegments.index[location.element]
          const chainIndex = hierarchy.chainAtomSegments.index[location.element]
          const position = unit.conformation.position(location.element, Vec3.zero())
          onResidueHover({
            residue: {
              chain: hierarchy.chains.auth_asym_id.value(chainIndex) || '_',
              residue_number: hierarchy.residues.auth_seq_id.value(residueIndex),
              insertion_code: (hierarchy.residues.pdbx_PDB_ins_code.value(residueIndex) || '').trim(),
            },
            residueName: hierarchy.atoms.auth_comp_id.value(location.element) || hierarchy.atoms.label_comp_id.value(location.element),
            atomName: hierarchy.atoms.label_atom_id.value(location.element),
            position: { x: position[0], y: position[1], z: position[2] },
          })
        })
      } catch (caught) {
        console.error('VenusSketch Mol* viewer failed to initialize', caught)
        plugin.current?.dispose()
        plugin.current = null
        if (!disposed) {
          onStateChange('error')
          setError('Could not start Mol*. Check WebGL support and reload the page.')
        }
      }
    }
    void create()
    return () => {
      disposed = true
      loadPdb.current = () => {}
      queueMicrotask(() => root?.unmount())
      onResidueHover(null)
      plugin.current?.dispose()
      plugin.current = null
    }
  }, [onResidueHover, onStateChange])

  useEffect(() => {
    loadPdb.current()
  }, [pdbText, visualKey])

  useImperativeHandle(ref, () => ({
    capture: () => {
      if (!target.current || !plugin.current?.canvas3d) return null
      const canvas = target.current.querySelector('canvas') as HTMLCanvasElement | null
      const state = plugin.current.canvas3d.camera.state
      if (!canvas || !state) return null
      const width = target.current.clientWidth
      const height = target.current.clientHeight
      return {
        screenshot: screenshot(canvas, width, height),
        camera: {
          position: toVec3(state.position),
          target: toVec3(state.target),
          up: toVec3(state.up),
          fov_deg: state.fov * 180 / Math.PI,
          viewport_width: width,
          viewport_height: height,
          projection: state.mode === 'orthographic' ? 'orthographic' : 'perspective',
        },
      }
    },
  }), [])

  return <>
    <div className="mol-target" ref={target} aria-label="Mol* protein viewer" />
    {error && <div className="overlay danger" role="alert">{error}</div>}
  </>
})

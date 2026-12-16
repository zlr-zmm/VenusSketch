import { type PointerEvent, useEffect, useRef } from 'react'
import type { Point2D } from './api'

type Props = {
  enabled: boolean
  points: Point2D[]
  width: number
  height: number
  onChange: (points: Point2D[]) => void
}

function paint(canvas: HTMLCanvasElement, points: Point2D[], append = false) {
  const context = canvas.getContext('2d')
  if (!context) return
  if (!append) context.clearRect(0, 0, canvas.width, canvas.height)
  if (points.length < 2) return
  context.strokeStyle = '#da4c24'
  context.lineWidth = 4
  context.lineCap = 'round'
  context.lineJoin = 'round'
  context.beginPath()
  context.moveTo(points[0].x, points[0].y)
  for (const point of points.slice(1)) context.lineTo(point.x, point.y)
  context.stroke()
}

export function SketchCanvas({ enabled, points, width, height, onChange }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const drawn = useRef<Point2D[]>([])
  const pointer = useRef<number | null>(null)

  useEffect(() => {
    pointer.current = null
    if (canvas.current) paint(canvas.current, points)
  }, [points, enabled, width, height])

  function point(event: PointerEvent<HTMLCanvasElement>): Point2D {
    const bounds = event.currentTarget.getBoundingClientRect()
    return {
      x: Math.min(width, Math.max(0, (event.clientX - bounds.left) * width / bounds.width)),
      y: Math.min(height, Math.max(0, (event.clientY - bounds.top) * height / bounds.height)),
    }
  }

  function start(event: PointerEvent<HTMLCanvasElement>) {
    if (!enabled || pointer.current !== null || event.button !== 0) return
    event.currentTarget.setPointerCapture(event.pointerId)
    pointer.current = event.pointerId
    drawn.current = [point(event)]
    paint(event.currentTarget, [])
  }

  function move(event: PointerEvent<HTMLCanvasElement>) {
    if (!enabled || pointer.current !== event.pointerId) return
    const next = point(event)
    const previous = drawn.current[drawn.current.length - 1]
    if (Math.hypot(next.x - previous.x, next.y - previous.y) < 2) return
    drawn.current.push(next)
    paint(event.currentTarget, [previous, next], true)
  }

  function finish(event: PointerEvent<HTMLCanvasElement>) {
    if (pointer.current !== event.pointerId) return
    if (event.type === 'pointerup') move(event)
    pointer.current = null
    if (enabled && event.type === 'pointerup' && drawn.current.length > 1) onChange(drawn.current)
    else paint(event.currentTarget, points)
  }

  return <canvas className="sketch-canvas" ref={canvas} width={width} height={height}
    aria-label="Sketch path" aria-disabled={!enabled} onPointerDown={start}
    onPointerMove={move} onPointerUp={finish} onPointerCancel={finish} onLostPointerCapture={finish}/>
}

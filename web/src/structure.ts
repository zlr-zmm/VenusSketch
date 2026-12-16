import type { ResidueRef } from './api'
import type { ViewerVisual } from './mol-viewer'

export function residueId(residue: ResidueRef) {
  return String(residue.residue_number) + residue.insertion_code
}

function parseAtom(line: string): ResidueRef {
  return {
    chain: line[21]?.trim() || '_',
    residue_number: Number(line.slice(22, 26)),
    insertion_code: line[26]?.trim() || '',
  }
}

export function parsePdb(text: string) {
  const residues: ResidueRef[] = []
  const seen = new Set<string>()
  const lines: string[] = []
  let models = 0
  for (const line of text.split(/\r\n?|\n/)) {
    if (line.startsWith('MODEL ') && ++models > 1) throw new Error('Choose a single PDB model before uploading.')
    if (!line.startsWith('ATOM  ')) continue
    if (line.length < 54 || /[^\x20-\x7e]/.test(line) || !/^[+-]?\d+$/.test(line.slice(22, 26).trim())) {
      throw new Error('Invalid ATOM record. Use fixed-width PDB format.')
    }
    for (const offset of [30, 38, 46]) {
      const field = line.slice(offset, offset + 8).trim()
      if (!field || !Number.isFinite(Math.fround(Number(field))) || /^0[xbo]/i.test(field)) {
        throw new Error('Invalid coordinates in an ATOM record.')
      }
    }
    lines.push(line)
    if (line.slice(12, 16).trim() !== 'CA') continue
    const residue = parseAtom(line)
    if (residues.length && residue.chain !== residues[0].chain) throw new Error('Select a single-chain PDB file.')
    if (seen.has(residueId(residue))) continue
    seen.add(residueId(residue))
    residues.push(residue)
  }
  if (residues.length < 2) throw new Error('Choose a PDB with at least two distinct Cα residues in ATOM records.')
  return { residues, lines }
}

export function visiblePdb(source: ReturnType<typeof parsePdb>, lower: number, upper: number) {
  const hidden = new Set(lower < 0 ? [] : source.residues.slice(lower + 1, upper).map(residueId))
  return source.lines.filter(line => {
    const residue = parseAtom(line)
    return residue.chain === source.residues[0].chain && !hidden.has(residueId(residue))
  }).map(line => line[21] === ' ' ? line.slice(0, 21) + 'A' + line.slice(22) : line).join('\n') + '\nEND\n'
}

export function resultVisual(chain: string, lower: number, count: number, reverse: boolean): ViewerVisual {
  const ref = (n: number) => ({ chain: chain === '_' ? 'A' : chain, residue_number: n, insertion_code: '' })
  const first = ref(lower + 1)
  const last = ref(lower + count + 2)
  return {
    mode: 'result',
    start: reverse ? last : first,
    end: reverse ? first : last,
    generated: Array.from({ length: count }, (_, index) => ref(lower + index + 2)),
  }
}

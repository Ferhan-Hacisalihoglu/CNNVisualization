import { useCallback, useEffect, useRef, useState } from 'react'
import type { CSSProperties, PointerEvent as ReactPointerEvent } from 'react'
import { ArrowUpRight, Layers3, RotateCcw, Scale } from 'lucide-react'

type FeatureMap = { name: string; values: number[][] }
type Layer = { name: string; label: string; shape: string; maps: FeatureMap[] }
type Prediction = { label: string; confidence: number }
type ClassifierResult = {
  prediction: string
  confidence: number
  predictions: Prediction[]
  classes: string[]
  class_probabilities: number[]
  layer_activations: Record<string, number[]>
  feature_maps: Layer[]
  inference_ms: number
}
type ComparisonResult = {
  distance: number
  similarity: number
  same_class: boolean
  threshold: number
  embedding1: number[]
  embedding2: number[]
  layer_activations: Record<string, number[]>
  inference_ms: number
}
type ModelMode = 'classifier' | 'compare'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const SHAPES = ['apple', 'banana', 'bicycle', 'book', 'butterfly', 'car', 'cat', 'chair', 'circle', 'clock', 'cloud', 'cup', 'envelope', 'eyeglasses', 'fish', 'house', 'ladder', 'star', 'sun', 'umbrella']
const LAYER_COLORS = ['#c7e27a', '#7ebda0', '#9298cc', '#bd9677']

function DrawPad({ title, detail, onImageChange }: { title: string; detail: string; onImageChange: (image: string | null) => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const drawing = useRef(false)
  const timer = useRef<number | null>(null)
  const [hasInk, setHasInk] = useState(false)
  const [brush, setBrush] = useState(20)

  useEffect(() => {
    const context = canvasRef.current?.getContext('2d')
    if (!context) return
    context.fillStyle = '#11151a'
    context.fillRect(0, 0, 560, 560)
    context.lineCap = 'round'
    context.lineJoin = 'round'
    context.strokeStyle = '#cef88b'
    context.lineWidth = brush
  }, [])

  const snapshot = useCallback(() => {
    if (canvasRef.current) onImageChange(canvasRef.current.toDataURL('image/png'))
  }, [onImageChange])

  const scheduleSnapshot = useCallback(() => {
    if (timer.current !== null) return
    timer.current = window.setTimeout(() => {
      timer.current = null
      snapshot()
    }, 300)
  }, [snapshot])

  const point = useCallback((event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!drawing.current) return
    const canvas = canvasRef.current!
    const rect = canvas.getBoundingClientRect()
    const context = canvas.getContext('2d')!
    context.lineTo((event.clientX - rect.left) * canvas.width / rect.width, (event.clientY - rect.top) * canvas.height / rect.height)
    context.stroke()
    setHasInk(true)
    scheduleSnapshot()
  }, [scheduleSnapshot])

  const start = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!
    const rect = canvas.getBoundingClientRect()
    const context = canvas.getContext('2d')!
    const x = (event.clientX - rect.left) * canvas.width / rect.width
    const y = (event.clientY - rect.top) * canvas.height / rect.height
    canvas.setPointerCapture(event.pointerId)
    drawing.current = true
    context.beginPath()
    context.arc(x, y, context.lineWidth / 2, 0, Math.PI * 2)
    context.fillStyle = context.strokeStyle as string
    context.fill()
    context.beginPath()
    context.moveTo(x, y)
    setHasInk(true)
    scheduleSnapshot()
  }

  const finish = () => {
    if (!drawing.current) return
    drawing.current = false
    canvasRef.current?.getContext('2d')?.closePath()
    if (timer.current !== null) window.clearTimeout(timer.current)
    timer.current = null
    snapshot()
  }

  const clear = () => {
    const canvas = canvasRef.current
    if (!canvas) return
    const context = canvas.getContext('2d')!
    context.fillStyle = '#11151a'
    context.fillRect(0, 0, canvas.width, canvas.height)
    context.beginPath()
    if (timer.current !== null) window.clearTimeout(timer.current)
    timer.current = null
    setHasInk(false)
    onImageChange(null)
  }

  return <section className="rounded-md border border-neutral-800 bg-surface p-4">
    <div className="mb-3 flex items-center justify-between">
      <div>
        <h2 className="font-display text-sm font-medium text-neutral-100">{title}</h2>
        <p className="mt-1 text-xs text-neutral-500">{detail}</p>
      </div>
      <button onClick={clear} className="inline-flex items-center gap-1.5 rounded px-2 py-1.5 text-xs text-neutral-400 transition hover:bg-neutral-800 hover:text-neutral-100" aria-label={title + ' çizimini temizle'}>
        <RotateCcw size={13} /> Temizle
      </button>
    </div>
    <div className="relative aspect-square overflow-hidden rounded border border-neutral-800 bg-[#11151a]">
      <canvas
        ref={canvasRef}
        width={560}
        height={560}
        onPointerDown={start}
        onPointerMove={point}
        onPointerUp={finish}
        onPointerCancel={finish}
        onPointerLeave={finish}
        aria-label={title + ' çizim alanı'}
        className="block h-full w-full touch-none cursor-crosshair"
      />
      {!hasInk && <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 text-center">
        <span className="font-display text-sm text-neutral-300">Buraya çiz</span>
        <span className="text-xs text-neutral-600">Fare veya dokunmatik kalem</span>
      </div>}
    </div>
    <div className="mt-3 flex items-center gap-3">
      <label className="whitespace-nowrap font-mono text-[10px] uppercase tracking-wider text-neutral-500">Fırça <span className="ml-1 text-neutral-300">{brush}</span></label>
      <input type="range" min="12" max="56" value={brush} onChange={event => {
        const value = Number(event.target.value)
        setBrush(value)
        if (canvasRef.current) canvasRef.current.getContext('2d')!.lineWidth = value
      }} className="h-1 flex-1 accent-lime-400" aria-label="Fırça kalınlığı" />
    </div>
  </section>
}

function FeatureTile({ map, color }: { map: FeatureMap; color: string }) {
  return <div className="grid w-9 shrink-0 justify-items-center gap-1">
    <div className="grid aspect-square w-8 grid-cols-8 gap-px rounded-sm border border-neutral-800 bg-black p-1" style={{ '--tile-color': color } as CSSProperties}>
      {map.values.flatMap((row, y) => row.map((value, x) => <i key={x + '-' + y} className="rounded-[1px]" style={{ backgroundColor: color, opacity: Math.min(.96, .08 + value * .88) }} />))}
    </div>
    <span className="font-mono text-[8px] text-neutral-600">{map.name}</span>
  </div>
}

function NetworkGraph({ result }: { result: ClassifierResult | null }) {
  const xs = [40, 190, 340, 490, 640, 812]
  const counts = [8, 8, 8, 8, 8, 20]
  const headings = ['GİRİŞ · 784', 'STEM · 32', 'STAGE 2 · 64', 'STAGE 3 · 128', 'DENSE · 128', 'SINIF · 20']
  const values = [
    Array.from({ length: 8 }, () => .28),
    result?.layer_activations.stem ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.stage2 ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.stage3 ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.classifier ?? Array.from({ length: 8 }, () => .08),
    result?.class_probabilities ?? Array.from({ length: 20 }, () => .015),
  ]
  const y = (column: number, index: number) => column === 5 ? 26 + index * 13.6 : 76 + index * 31

  return <div className="overflow-x-auto">
    <svg viewBox="0 0 852 320" role="img" aria-label="Sinir ağı katmanlarının görünümü" className="my-2 block w-full min-w-[660px]">
      {headings.map((heading, column) => <text key={heading} x={xs[column]} y="20" textAnchor="middle" className="fill-neutral-500 font-mono text-[8px]">{heading}</text>)}
      {counts.slice(0, -1).flatMap((count, column) => Array.from({ length: count * counts[column + 1] }, (_, index) => {
        const targetCount = counts[column + 1]
        const from = Math.floor(index / targetCount)
        const to = index % targetCount
        const strength = values[column][from] * values[column + 1][to]
        return <line key={column + '-' + from + '-' + to} x1={xs[column] + 12} y1={y(column, from)} x2={xs[column + 1] - 12} y2={y(column + 1, to)} stroke="#b8d779" style={{ opacity: result ? .08 + Math.min(.7, strength * 1.5) : .07, strokeWidth: result ? .45 + strength * 1.8 : .45 }} />
      }))}
      {counts.flatMap((count, column) => Array.from({ length: count }, (_, index) => <g key={column + '-' + index}>
        {column === 5 && <title>{result?.classes[index] ?? SHAPES[index]} · {((result?.class_probabilities[index] ?? 0) * 100).toFixed(1)}%</title>}
        <circle cx={xs[column]} cy={y(column, index)} r={column === 5 ? 4.4 : 9} fill={LAYER_COLORS[Math.min(column, 3)]} fillOpacity={.2 + Math.min(.75, (values[column][index] ?? 0) * 1.2)} />
        {column > 0 && column < 5 && <text x={xs[column]} y={y(column, index) + 2.5} textAnchor="middle" className="fill-neutral-100 font-mono text-[6px]">{String(index + 1).padStart(2, '0')}</text>}
      </g>))}
    </svg>
    <div className="flex items-center justify-between gap-3 border-t border-neutral-800 pt-2 text-[8px] font-mono uppercase tracking-wider text-neutral-500">
      <span>Girişten sınıf çıkışına</span><span>28×28 <b className="px-1 text-lime-400">→</b> 3 Conv <b className="px-1 text-lime-400">→</b> 20</span>
    </div>
  </div>
}

function SiameseNetworkGraph({ result }: { result: ComparisonResult | null }) {
  const xs = [40, 190, 340, 490, 640, 812]
  const counts = [8, 8, 8, 8, 8, 8]
  const headings = ['GİRİŞ · 784', 'STEM · 32', 'STAGE 2 · 64', 'STAGE 3 · 128', 'DENSE · 128', 'VEKTÖR · 32']
  const vectorStrength = Array.from({ length: 8 }, (_, index) => {
    if (!result) return .06
    const average = (Math.abs(result.embedding1[index]) + Math.abs(result.embedding2[index])) / 2
    const maximum = Math.max(...result.embedding1.slice(0, 8).map(Math.abs), ...result.embedding2.slice(0, 8).map(Math.abs), 1e-8)
    return average / maximum
  })
  const values = [
    Array.from({ length: 8 }, () => .28),
    result?.layer_activations.stem ?? Array.from({ length: 8 }, () => .04),
    result?.layer_activations.stage2 ?? Array.from({ length: 8 }, () => .04),
    result?.layer_activations.stage3 ?? Array.from({ length: 8 }, () => .04),
    result?.layer_activations.dense ?? Array.from({ length: 8 }, () => .04),
    vectorStrength,
  ]
  const y = (_column: number, index: number) => 76 + index * 31

  return <div className="overflow-x-auto">
    <svg viewBox="0 0 852 320" role="img" aria-label="Siamese ağının 32 boyutlu temsil katmanları" className="my-2 block w-full min-w-[660px]">
      {headings.map((heading, column) => <text key={heading} x={xs[column]} y="20" textAnchor="middle" className="fill-neutral-500 font-mono text-[8px]">{heading}</text>)}
      {counts.slice(0, -1).flatMap((count, column) => Array.from({ length: count * counts[column + 1] }, (_, index) => {
        const targetCount = counts[column + 1]
        const from = Math.floor(index / targetCount)
        const to = index % targetCount
        const strength = Math.sqrt(values[column][from] * values[column + 1][to])
        return <line key={column + '-' + from + '-' + to} x1={xs[column] + 12} y1={y(column, from)} x2={xs[column + 1] - 12} y2={y(column + 1, to)} stroke="#c7e27a" strokeLinecap="round" style={{ opacity: result ? .035 + Math.pow(strength, .7) * .9 : .07, strokeWidth: result ? .35 + strength * 1.5 : .45, filter: result && strength > .5 ? 'drop-shadow(0 0 2px #c7e27a)' : undefined }} />
      }))}
      {counts.flatMap((count, column) => Array.from({ length: count }, (_, index) => <g key={column + '-' + index}>
        {column === 5 && <title>Vektör boyutu {index + 1} · A/B ortalama aktivasyonu {(vectorStrength[index] * 100).toFixed(0)}%</title>}
        <circle cx={xs[column]} cy={y(column, index)} r={column === 5 ? 4.4 : 9} fill={LAYER_COLORS[Math.min(column, 3)]} fillOpacity={.12 + Math.min(.84, (values[column][index] ?? 0) * .88)} />
        {column > 0 && column < 5 && <text x={xs[column]} y={y(column, index) + 2.5} textAnchor="middle" className="fill-neutral-100 font-mono text-[6px]">{String(index + 1).padStart(2, '0')}</text>}
      </g>))}
    </svg>
    <div className="flex items-center justify-between gap-3 border-t border-neutral-800 pt-2 text-[8px] font-mono uppercase tracking-wider text-neutral-500">
      <span>Girişten ortak kodlayıcıya</span><span>28×28 <b className="px-1 text-lime-400">→</b> 3 Conv <b className="px-1 text-lime-400">→</b> 32</span>
    </div>
  </div>
}

function SimilarityBars({ result }: { result: ComparisonResult }) {
  return <div className="mt-5 border-t border-neutral-800 pt-4">
    <div className="mb-3 flex items-center justify-between">
      <h3 className="text-xs font-medium text-neutral-300">Ortak 32 boyutlu temsil</h3>
      <span className="font-mono text-[9px] text-neutral-600">SİAMEZ KODLAYICI</span>
    </div>
    {[['A', result.embedding1, 'bg-lime-300'], ['B', result.embedding2, 'bg-teal-300']].map(([label, vector, color]) => <div key={label as string} className="mb-2 flex items-center gap-2">
      <span className="w-3 font-mono text-[9px] text-neutral-500">{label as string}</span>
      <div className="flex h-7 flex-1 items-end gap-[2px]">
        {(vector as number[]).map((value, index) => <i key={index} className={'flex-1 rounded-t-sm ' + color} style={{ height: Math.max(3, Math.abs(value) * 100) + '%' }} />)}
      </div>
    </div>)}
  </div>
}

function App() {
  const [mode, setMode] = useState<ModelMode>('classifier')
  const [activeTab, setActiveTab] = useState<'network' | 'maps'>('network')
  const [activeCompareTab, setActiveCompareTab] = useState<'network' | 'vectors'>('network')
  const [classifierImage, setClassifierImage] = useState<string | null>(null)
  const [leftImage, setLeftImage] = useState<string | null>(null)
  const [rightImage, setRightImage] = useState<string | null>(null)
  const [classifierResult, setClassifierResult] = useState<ClassifierResult | null>(null)
  const [comparison, setComparison] = useState<ComparisonResult | null>(null)
  const [classifierLoading, setClassifierLoading] = useState(false)
  const [comparisonLoading, setComparisonLoading] = useState(false)
  const [error, setError] = useState('')
  const [connected, setConnected] = useState(false)

  useEffect(() => {
    let active = true
    const check = async () => {
      try {
        const response = await fetch(API_URL + '/api/health')
        if (active) setConnected(response.ok)
      } catch {
        if (active) setConnected(false)
      }
    }
    void check()
    const interval = window.setInterval(() => { void check() }, 2500)
    return () => { active = false; window.clearInterval(interval) }
  }, [])

  useEffect(() => {
    if (mode !== 'classifier' || !classifierImage) {
      if (!classifierImage) setClassifierResult(null)
      return
    }
    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      setClassifierLoading(true)
      setError('')
      try {
        const response = await fetch(API_URL + '/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: classifierImage }),
          signal: controller.signal,
        })
        if (!response.ok) throw new Error((await response.json()).detail || 'Tahmin alınamadı.')
        setClassifierResult(await response.json())
      } catch (cause) {
        if (!(cause instanceof DOMException && cause.name === 'AbortError')) setError(cause instanceof Error ? cause.message : 'API bağlantısı kurulamadı.')
      } finally {
        if (!controller.signal.aborted) setClassifierLoading(false)
      }
    }, 80)
    return () => { window.clearTimeout(timer); controller.abort() }
  }, [classifierImage, mode])

  useEffect(() => {
    if (mode !== 'compare' || !leftImage || !rightImage) {
      setComparison(null)
      return
    }
    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      setComparisonLoading(true)
      setError('')
      try {
        const response = await fetch(API_URL + '/api/compare', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image1: leftImage, image2: rightImage }),
          signal: controller.signal,
        })
        if (!response.ok) throw new Error((await response.json()).detail || 'Karşılaştırma yapılamadı.')
        setComparison(await response.json())
      } catch (cause) {
        if (!(cause instanceof DOMException && cause.name === 'AbortError')) setError(cause instanceof Error ? cause.message : 'API bağlantısı kurulamadı.')
      } finally {
        if (!controller.signal.aborted) setComparisonLoading(false)
      }
    }, 80)
    return () => { window.clearTimeout(timer); controller.abort() }
  }, [leftImage, rightImage, mode])

  const predictions = classifierResult?.predictions ?? []
  const modelInfo = mode === 'classifier'
    ? { name: 'Model 01 · Sınıflandırıcı', parameters: '1.083.540', score: '%93,20', scoreLabel: 'sınıf doğruluğu' }
    : { name: 'Model 02 · Benzerlik', parameters: '1.085.088', score: '%87,06', scoreLabel: 'çift doğruluğu' }

  return <div className="min-h-screen bg-canvas font-sans text-neutral-200 antialiased">
    <header className="border-b border-neutral-800/90">
      <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        <a href="#top" className="flex items-center gap-2.5 text-sm font-semibold tracking-tight text-neutral-100">
          <span className="grid h-7 w-7 place-items-center rounded border border-neutral-700 bg-neutral-900 text-lime-300"><Layers3 size={15} /></span>
          Neural Canvas
        </a>
        <div className="hidden items-center gap-3 font-mono text-[9px] uppercase tracking-[.14em] text-neutral-500 sm:flex">
          <span className="h-1.5 w-1.5 rounded-full bg-lime-400" /> Quick, Draw! <span className="text-neutral-700">/</span> 20 şekil
        </div>
        <span className="flex items-center gap-2" title={connected ? 'API hazır' : 'API bekleniyor'} aria-label={connected ? 'API hazır' : 'API bekleniyor'}>
          <i className={'h-2 w-2 rounded-full ' + (connected ? 'bg-lime-400' : 'bg-amber-400')} />
          <span className="sr-only">{connected ? 'API hazır' : 'API bekleniyor'}</span>
        </span>
      </div>
    </header>

    <main id="top" className="mx-auto max-w-7xl px-4 pb-10 pt-7 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="font-mono text-[9px] uppercase tracking-[.15em] text-neutral-500">Etkileşimli model laboratuvarı</p>
          <h1 className="mt-2 font-display text-2xl font-medium tracking-tight text-neutral-100 sm:text-3xl">
            {mode === 'classifier' ? 'Bir şekil çiz.' : 'İki çizimi karşılaştır.'}
          </h1>
        </div>
        <p className="max-w-md text-xs leading-5 text-neutral-500">
          {mode === 'classifier' ? 'Ağın tahminini ve çizimden çıkardığı katmanları canlı izle.' : 'Aynı ağ iki çizimi kodlar; aradaki uzaklık benzerliği gösterir.'}
        </p>
      </div>

      <div role="tablist" aria-label="Model seçimi" className="mb-5 flex border-b border-neutral-800">
        <button role="tab" aria-selected={mode === 'classifier'} onClick={() => { setMode('classifier'); setError('') }} className={'border-b-2 px-3 py-2.5 text-xs transition ' + (mode === 'classifier' ? 'border-lime-400 text-neutral-100' : 'border-transparent text-neutral-500 hover:text-neutral-300')}>
          <span className="mr-2 font-mono text-[9px] text-neutral-600">01</span> Sınıflandır
        </button>
        <button role="tab" aria-selected={mode === 'compare'} onClick={() => { setMode('compare'); setError('') }} className={'border-b-2 px-3 py-2.5 text-xs transition ' + (mode === 'compare' ? 'border-lime-400 text-neutral-100' : 'border-transparent text-neutral-500 hover:text-neutral-300')}>
          <span className="mr-2 font-mono text-[9px] text-neutral-600">02</span> İki çizimi karşılaştır
        </button>
      </div>

      {mode === 'classifier' ? <section className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(300px,0.78fr)_minmax(0,1.22fr)]">
        <DrawPad title="Çizim alanı" detail="Tek çizim · 28 × 28 piksel giriş" onImageChange={setClassifierImage} />
        <div className="flex min-w-0 flex-col gap-4">
          <section className="rounded-md border border-neutral-800 bg-surface p-4">
            <div className="flex items-start justify-between">
              <div><h2 className="font-display text-sm font-medium text-neutral-100">Sınıf tahmini</h2><p className="mt-1 text-xs text-neutral-500">Olasılığı en yüksek sonuçlar</p></div>
              <span className="font-mono text-[9px] uppercase tracking-wider text-neutral-600">{classifierLoading ? 'Hesaplanıyor' : classifierResult ? 'Güncel' : 'Çizim bekleniyor'}</span>
            </div>
            <div className="my-3 flex items-center justify-between border-l-2 border-lime-400 bg-neutral-900/80 px-3 py-2.5">
              <div><span className="block font-mono text-[8px] uppercase tracking-widest text-neutral-500">İlk tahmin</span><strong className="mt-1 block font-display text-lg font-medium capitalize text-neutral-100">{classifierResult?.prediction ?? '—'}</strong></div>
              <span className="font-display text-lg text-lime-300">{classifierResult ? (classifierResult.confidence * 100).toFixed(1) + '%' : '—'}</span>
            </div>
            <div className="space-y-2.5">
              {predictions.length ? predictions.map((item, index) => <div key={item.label} className="grid grid-cols-[1.25rem_5rem_1fr_2.5rem] items-center gap-2 text-[10px]">
                <span className={'font-mono ' + (index === 0 ? 'text-lime-300' : 'text-neutral-600')}>{String(index + 1).padStart(2, '0')}</span>
                <span className="truncate capitalize text-neutral-300">{item.label}</span>
                <span className="h-[3px] overflow-hidden rounded bg-neutral-800"><i className="block h-full rounded bg-lime-300" style={{ width: Math.max(3, item.confidence * 100) + '%' }} /></span>
                <span className="text-right font-mono text-neutral-500">{(item.confidence * 100).toFixed(1)}%</span>
              </div>) : [0, 1, 2].map(index => <div key={index} className="grid grid-cols-[1.25rem_5rem_1fr_2.5rem] items-center gap-2 text-[10px] text-neutral-700"><span>—</span><span>—</span><span className="h-[3px] rounded bg-neutral-800" /><span className="text-right">—</span></div>)}
            </div>
            <div className="mt-3 border-t border-neutral-800 pt-2 font-mono text-[9px] text-neutral-600">{classifierResult ? classifierResult.inference_ms.toFixed(0) + ' ms' : 'Tahmin çizdikçe yenilenir'}</div>
          </section>

          <section className="min-w-0 rounded-md border border-neutral-800 bg-surface p-4">
            <div className="flex items-center justify-between">
              <div><h2 className="font-display text-sm font-medium text-neutral-100">Ağın iç temsili</h2><p className="mt-1 text-xs text-neutral-500">Aktivasyonlar çizimle birlikte güncellenir</p></div>
              <span className="font-mono text-[9px] text-neutral-600">3 CONV + FC</span>
            </div>
            <div className="mt-3 flex gap-4 border-b border-neutral-800">
              <button onClick={() => setActiveTab('network')} className={'border-b-2 pb-2 text-[10px] ' + (activeTab === 'network' ? 'border-lime-400 text-neutral-200' : 'border-transparent text-neutral-500')}>Ağ bağlantıları</button>
              <button onClick={() => setActiveTab('maps')} className={'border-b-2 pb-2 text-[10px] ' + (activeTab === 'maps' ? 'border-lime-400 text-neutral-200' : 'border-transparent text-neutral-500')}>Özellik haritaları</button>
            </div>
            {activeTab === 'maps' ? <div className="space-y-2 pt-3">
              {(classifierResult?.feature_maps ?? [
                { name: 'stem', label: 'Kenarlar ve çizgiler', shape: '28×28 · 32 filtre', maps: [] },
                { name: 'stage2', label: 'Basit şekiller', shape: '14×14 · 64 filtre', maps: [] },
                { name: 'stage3', label: 'Şekil birleşimleri', shape: '7×7 · 128 filtre', maps: [] },
              ]).map((layer, layerIndex) => <div key={layer.name} className="grid grid-cols-[112px_1fr] items-center gap-2 border-b border-neutral-800/70 py-2 last:border-0">
                <div className="flex items-center gap-2"><span className="h-5 w-1 rounded" style={{ backgroundColor: LAYER_COLORS[layerIndex] }} /><span><b className="block text-[9px] font-medium text-neutral-300">{layer.label}</b><small className="font-mono text-[8px] text-neutral-600">{layer.shape}</small></span></div>
                <div className="flex min-w-0 gap-1.5 overflow-hidden">
                  {layer.maps.length ? layer.maps.slice(0, 8).map(map => <FeatureTile key={map.name} map={map} color={LAYER_COLORS[layerIndex]} />) : Array.from({ length: 8 }, (_, index) => <div key={index} className="grid w-8 shrink-0 aspect-square grid-cols-8 gap-px rounded-sm border border-neutral-800 bg-black p-1">{Array.from({ length: 64 }, (_, cell) => <i key={cell} className="rounded-[1px]" style={{ backgroundColor: LAYER_COLORS[layerIndex], opacity: ((index * 7 + cell * 3) % 9) / 55 }} />)}</div>)}
                </div>
              </div>)}
            </div> : <NetworkGraph result={classifierResult} />}
            <div className="mt-2 flex justify-between border-t border-neutral-800 pt-2 font-mono text-[8px] uppercase tracking-wider text-neutral-600"><span>Girişten çıkışa</span><span>28×28 <b className="px-1 text-lime-400">→</b> 3 Conv <b className="px-1 text-lime-400">→</b> 20</span></div>
          </section>
        </div>
      </section> : <>
        <section className="grid grid-cols-1 items-start gap-4 xl:grid-cols-[minmax(300px,0.78fr)_minmax(0,1.22fr)]">
        <div className="flex flex-col gap-4">
          <DrawPad title="Çizim A" detail="İlk şekil" onImageChange={setLeftImage} />
          <DrawPad title="Çizim B" detail="İkinci şekil" onImageChange={setRightImage} />
        </div>
        <div className="flex flex-col gap-4">
        <section className="rounded-md border border-neutral-800 bg-surface p-4">
          <div className="flex items-center gap-2 text-lime-300"><Scale size={16} /><h2 className="font-display text-sm font-medium text-neutral-100">Benzerlik</h2></div>
          <p className="mt-1 text-xs leading-5 text-neutral-500">İki çizim aynı paylaşılan kodlayıcıdan geçer. Yakın vektörler benzer şekilleri gösterir.</p>
          <div className="my-5 border-l-2 border-neutral-700 bg-neutral-900/80 px-3 py-3" style={{ borderLeftColor: comparison ? comparison.same_class ? '#c7e27a' : '#bd9677' : undefined }}>
            <span className="block font-mono text-[8px] uppercase tracking-widest text-neutral-500">Model kararı</span>
            <strong className="mt-1 block font-display text-xl font-medium text-neutral-100">{comparison ? comparison.same_class ? 'Benzer çizimler' : 'Farklı çizimler' : 'İki çizim bekleniyor'}</strong>
            <div className="mt-3 flex items-end justify-between"><span className="text-xs text-neutral-500">Benzerlik göstergesi</span><span className="font-display text-lg text-lime-300">{comparison ? (comparison.similarity * 100).toFixed(1) + '%' : '—'}</span></div>
            <div className="mt-1.5 h-1 overflow-hidden rounded bg-neutral-800"><i className="block h-full rounded bg-lime-300 transition-all" style={{ width: comparison ? (comparison.similarity * 100) + '%' : '0%' }} /></div>
          </div>
          <div className="grid grid-cols-2 gap-3 border-b border-neutral-800 pb-4">
            <div><span className="block text-[10px] text-neutral-500">Vektör uzaklığı</span><strong className="mt-1 block font-mono text-sm text-neutral-200">{comparison ? comparison.distance.toFixed(3) : '—'}</strong></div>
            <div><span className="block text-[10px] text-neutral-500">Karar eşiği</span><strong className="mt-1 block font-mono text-sm text-neutral-200">0.500</strong></div>
          </div>
          {comparisonLoading && <p className="mt-3 text-xs text-lime-300">Çizimler karşılaştırılıyor…</p>}
          {!comparison && !comparisonLoading && <p className="mt-3 text-[10px] leading-4 text-neutral-600">İki panoya da çizim yaptığında karşılaştırma otomatik başlar.</p>}
          {error && <p className="mt-3 text-xs text-rose-300">{error}</p>}
          <div className="mt-4 border-t border-neutral-800 pt-3 text-[10px] leading-4 text-neutral-500">Uzaklık 0,5’in altındaysa model çifti benzer kabul eder.</div>
        </section>
        <section className="min-w-0 rounded-md border border-neutral-800 bg-surface p-4">
          <div className="flex items-center justify-between">
            <div><h2 className="font-display text-sm font-medium text-neutral-100">Ağın iç temsili</h2><p className="mt-1 text-xs text-neutral-500">İki çizimin ortak kodlayıcıdaki temsili</p></div>
            <span className="font-mono text-[9px] text-neutral-600">3 CONV + FC</span>
          </div>
          <div className="mt-3 flex gap-4 border-b border-neutral-800">
            <button onClick={() => setActiveCompareTab('network')} className={'border-b-2 pb-2 text-[10px] ' + (activeCompareTab === 'network' ? 'border-lime-400 text-neutral-200' : 'border-transparent text-neutral-500')}>Ağ bağlantıları</button>
            <button onClick={() => setActiveCompareTab('vectors')} className={'border-b-2 pb-2 text-[10px] ' + (activeCompareTab === 'vectors' ? 'border-lime-400 text-neutral-200' : 'border-transparent text-neutral-500')}>Vektör temsilleri</button>
          </div>
          {activeCompareTab === 'network' ? <SiameseNetworkGraph result={comparison} /> : comparison ? <SimilarityBars result={comparison} /> : <p className="py-8 text-center text-[10px] text-neutral-600">Vektörleri görmek için iki çizimi de tamamla.</p>}
          <div className="mt-2 flex justify-between border-t border-neutral-800 pt-2 font-mono text-[8px] uppercase tracking-wider text-neutral-600"><span>Girişten ortak temsile</span><span>28×28 <b className="px-1 text-lime-400">→</b> 3 Conv <b className="px-1 text-lime-400">→</b> 32</span></div>
        </section>
        </div>
        </section>
      </>}

      {error && mode === 'classifier' && <p className="mt-3 text-xs text-rose-300">{error}</p>}

      <footer className="mt-6 border-y border-neutral-800">
        <div className="grid grid-cols-2 divide-x divide-neutral-800 md:grid-cols-4">
          <div className="py-3 pr-3"><span className="block font-mono text-[8px] uppercase tracking-wider text-neutral-600">Model</span><strong className="mt-1 block text-xs font-medium text-neutral-300">{modelInfo.name}</strong></div>
          <div className="px-3 py-3"><span className="block font-mono text-[8px] uppercase tracking-wider text-neutral-600">Parametre</span><strong className="mt-1 block font-display text-sm font-medium text-neutral-200">{modelInfo.parameters}</strong></div>
          <div className="border-t border-neutral-800 py-3 pr-3 md:border-t-0 md:px-3"><span className="block font-mono text-[8px] uppercase tracking-wider text-neutral-600">Test sonucu</span><strong className="mt-1 block text-xs font-medium text-neutral-300">{modelInfo.score} <span className="font-normal text-neutral-500">{modelInfo.scoreLabel}</span></strong></div>
          <div className="border-t border-neutral-800 py-3 md:border-t-0 md:pl-3"><span className="block font-mono text-[8px] uppercase tracking-wider text-neutral-600">Eğitim verisi</span><strong className="mt-1 block text-xs font-medium text-neutral-300">40.000 çizim · 20 şekil</strong></div>
        </div>
      </footer>

      <section className="mt-6">
        <div className="mb-3 flex items-baseline justify-between gap-3"><h2 className="font-display text-sm font-medium text-neutral-200">Modelin bildiği şekiller</h2><span className="font-mono text-[9px] text-neutral-600">20 SINIF</span></div>
        <ul className="flex flex-wrap gap-1.5">{SHAPES.map((shape, index) => <li key={shape} className="rounded-sm border border-neutral-800 px-2 py-1 text-[10px] capitalize text-neutral-400"><span className="mr-1.5 font-mono text-[8px] text-neutral-700">{String(index + 1).padStart(2, '0')}</span>{shape}</li>)}</ul>
      </section>
      <div className="mt-7 flex items-center justify-between text-[9px] text-neutral-700"><span>Neural Canvas</span><a className="flex items-center gap-1 hover:text-neutral-400" href="https://quickdraw.withgoogle.com/data" target="_blank" rel="noreferrer">Quick, Draw! veri kümesi <ArrowUpRight size={11} /></a></div>
    </main>
  </div>
}

export default App

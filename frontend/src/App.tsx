import { useCallback, useEffect, useRef, useState } from 'react'
import type { CSSProperties, PointerEvent as ReactPointerEvent } from 'react'
import { ArrowDown, ArrowUpRight, Layers3, RotateCcw } from 'lucide-react'

type FeatureMap = { name: string; values: number[][] }
type Layer = { name: string; label: string; shape: string; maps: FeatureMap[] }
type Prediction = { label: string; confidence: number }
type Result = { prediction: string; confidence: number; predictions: Prediction[]; classes: string[]; class_probabilities: number[]; layer_activations: Record<string, number[]>; feature_maps: Layer[]; inference_ms: number }

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const SAMPLES = ['apple', 'banana', 'bicycle', 'book', 'butterfly', 'car', 'cat', 'chair', 'circle', 'clock', 'cloud', 'cup', 'envelope', 'eyeglasses', 'fish', 'house', 'ladder', 'star', 'sun', 'umbrella']
const LAYER_COLORS = ['#c7f26b', '#71dbbd', '#8f9fff', '#f2ad7e']

function FeatureTile({ map, color }: { map: FeatureMap; color: string }) {
  return <div className="feature-tile"><div className="tile-grid" style={{ '--tile-color': color } as CSSProperties}>{map.values.flatMap((row, y) => row.map((v, x) => <i key={`${x}-${y}`} style={{ opacity: Math.min(.96, .08 + v * .88) }} />))}</div><span>{map.name}</span></div>
}

function NetworkGraph({ result }: { result: Result | null }) {
  const xs = [40, 190, 340, 490, 640, 812]
  const columns = [8, 8, 8, 8, 8, 20]
  const titles = ['GİRİŞ · 784 PX', 'STEM · 32', 'STAGE 2 · 64', 'STAGE 3 · 128', 'DENSE · 128', 'ÇIKIŞ · 20']
  const activations = [
    Array.from({ length: 8 }, () => .28),
    result?.layer_activations.stem ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.stage2 ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.stage3 ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.classifier ?? Array.from({ length: 8 }, () => .08),
    result?.class_probabilities ?? Array.from({ length: 20 }, () => .015),
  ]
  const ys = (column: number, index: number) => column === 5 ? 26 + index * 13.6 : 76 + index * 31
  return <div className="network-graph-wrap"><svg className="network-graph" viewBox="0 0 852 320" role="img" aria-label="Çizimin CNN katmanlarından geçişi">
    {titles.map((title, column) => <text key={title} className="graph-title" x={xs[column]} y="20" textAnchor="middle">{title}</text>)}
    {columns.slice(0, -1).flatMap((count, column) => Array.from({ length: count * columns[column + 1] }, (_, index) => {
      const targetCount = columns[column + 1]
      const source = Math.floor(index / targetCount)
      const target = index % targetCount
      const strength = activations[column][source] * activations[column + 1][target]
      return <line key={`${column}-${source}-${target}`} className="graph-edge" x1={xs[column] + 12} y1={ys(column, source)} x2={xs[column + 1] - 12} y2={ys(column + 1, target)} style={{ opacity: result ? .08 + Math.min(.7, strength * 1.5) : .075, strokeWidth: result ? 0.45 + strength * 1.8 : .45 }} />
    }))}
    {columns.map((count, column) => Array.from({ length: count }, (_, index) => {
      const value = activations[column][index] ?? 0
      const radius = column === 5 ? 4.4 : 9
      return <g key={`${column}-${index}`} className="graph-neuron" style={{ '--neuron-color': LAYER_COLORS[Math.min(column, 3)] } as CSSProperties}>
        {column === 5 && <title>{result?.classes[index] ?? SAMPLES[index]} · {((result?.class_probabilities[index] ?? 0) * 100).toFixed(1)}%</title>}
        <circle cx={xs[column]} cy={ys(column, index)} r={radius} style={{ opacity: .26 + Math.min(.74, value * 1.2) }} />
        {column > 0 && column < 5 && <text x={xs[column]} y={ys(column, index) + 2.5} textAnchor="middle">{String(index + 1).padStart(2, '0')}</text>}
      </g>
    }))}
  </svg><div className="graph-legend"><span><i className="legend-neuron"/> Nöron aktivasyonu</span><span>28 × 28 GİRİŞ <b>→</b> 3 KONVOLÜSYON AŞAMASI <b>→</b> 20 SINIF</span></div></div>
}

function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const drawing = useRef(false)
  const hasDrawingRef = useRef(false)
  const predictionTimer = useRef<number | null>(null)
  const predictionRequest = useRef<AbortController | null>(null)
  const predictionId = useRef(0)
  const predictionRunning = useRef(false)
  const predictionPending = useRef(false)
  const predictRef = useRef<() => void>(() => {})
  const [hasDrawing, setHasDrawing] = useState(false)
  const [result, setResult] = useState<Result | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [brush, setBrush] = useState(20)
  const [activeTab, setActiveTab] = useState<'maps' | 'network'>('network')
  const [connected, setConnected] = useState(false)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')!
    ctx.fillStyle = '#11151a'; ctx.fillRect(0, 0, canvas.width, canvas.height)
    ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = '#cef88b'; ctx.lineWidth = brush
    let alive = true
    const check = async () => {
      try { const response = await fetch(`${API_URL}/api/health`); if (alive) setConnected(response.ok) }
      catch { if (alive) setConnected(false) }
    }
    void check()
    const healthTimer = window.setInterval(() => { void check() }, 2500)
    return () => { alive = false; window.clearInterval(healthTimer) }
  }, [])

  const draw = useCallback((event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!drawing.current) return
    const canvas = canvasRef.current!
    const rect = canvas.getBoundingClientRect()
    const x = (event.clientX - rect.left) * canvas.width / rect.width
    const y = (event.clientY - rect.top) * canvas.height / rect.height
    const ctx = canvas.getContext('2d')!
    ctx.lineTo(x, y); ctx.stroke(); hasDrawingRef.current = true; setHasDrawing(true)
    if (predictionTimer.current === null) {
      predictionTimer.current = window.setTimeout(() => {
        predictionTimer.current = null
        predictRef.current()
      }, 300)
    }
  }, [])

  const startDraw = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!
    canvas.setPointerCapture(event.pointerId)
    drawing.current = true
    const rect = canvas.getBoundingClientRect()
    const ctx = canvas.getContext('2d')!
    const x = (event.clientX - rect.left) * canvas.width / rect.width
    const y = (event.clientY - rect.top) * canvas.height / rect.height
    ctx.beginPath(); ctx.arc(x, y, ctx.lineWidth / 2, 0, Math.PI * 2); ctx.fillStyle = ctx.strokeStyle as string; ctx.fill(); ctx.beginPath(); ctx.moveTo(x, y)
    hasDrawingRef.current = true; setHasDrawing(true)
    draw(event)
  }

  const stopDraw = () => {
    const hadStroke = drawing.current
    drawing.current = false
    if (canvasRef.current) canvasRef.current.getContext('2d')!.closePath()
    if (hadStroke) {
      if (predictionTimer.current !== null) window.clearTimeout(predictionTimer.current)
      predictionTimer.current = null
      predictRef.current()
    }
  }

  const clear = () => {
    const canvas = canvasRef.current!
    const ctx = canvas.getContext('2d')!
    ctx.fillStyle = '#11151a'; ctx.fillRect(0, 0, canvas.width, canvas.height); ctx.beginPath()
    hasDrawingRef.current = false
    if (predictionTimer.current !== null) window.clearTimeout(predictionTimer.current)
    predictionTimer.current = null
    predictionRequest.current?.abort(); predictionId.current += 1
    predictionPending.current = false
    setHasDrawing(false); setResult(null); setError(''); setLoading(false)
  }

  const predict = async () => {
    if (!canvasRef.current || !hasDrawingRef.current) return
    if (predictionRunning.current) { predictionPending.current = true; return }
    const controller = new AbortController()
    predictionRequest.current = controller
    const requestId = ++predictionId.current
    predictionRunning.current = true
    setLoading(true); setError('')
    try {
      const response = await fetch(`${API_URL}/api/predict`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image: canvasRef.current.toDataURL('image/png') }), signal: controller.signal })
      if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(body.detail || 'Tahmin alınamadı.') }
      const data: Result = await response.json()
      if (requestId === predictionId.current) setResult(data)
    } catch (e) {
      if (requestId === predictionId.current && !(e instanceof DOMException && e.name === 'AbortError')) setError(e instanceof Error ? e.message : 'API bağlantısı kurulamadı.')
    } finally {
      predictionRunning.current = false
      if (requestId === predictionId.current) setLoading(false)
      if (predictionPending.current && hasDrawingRef.current) {
        predictionPending.current = false
        predictRef.current()
      }
    }
  }
  predictRef.current = () => { void predict() }

  const top = result?.predictions ?? []

  return <div className="app-shell">
    <header className="topbar">
      <a className="brand" href="#top"><span className="brand-mark"><Layers3 size={17} /></span><span>neural<span className="brand-light">canvas</span></span><span className="brand-beta">LAB</span></a>
      <div className="top-center"><span className="live-dot" /><span>CANLI AĞ GÖRSELLEŞTİRMESİ</span><span className="top-divider" /><span className="mono">MODEL 01 / QUICK DRAW</span></div>
    </header>

    <main id="top" className="main-content">
      <section className="page-intro"><div><span className="eyebrow">EL ÇİZİMİ · CANLI CNN</span><h1>Çiz, ağın nasıl gördüğünü izle.</h1></div><p>Çizgin, tahmine ve özellik haritalarına anında yansır.</p></section>
      <section className="workspace">
        <article className="panel draw-panel">
          <div className="panel-head"><div className="panel-title"><div><h2>Çizim alanı</h2><p>28 × 28 piksel giriş</p></div></div></div>
          <div className="canvas-shell"><canvas ref={canvasRef} width={560} height={560} onPointerDown={startDraw} onPointerMove={draw} onPointerUp={stopDraw} onPointerCancel={stopDraw} onPointerLeave={stopDraw} aria-label="Çizim panosu" />{!hasDrawing && <div className="canvas-hint"><span>Çizmeye başla</span><small>Fare veya dokunmatik kalem kullan</small></div>}</div>
          <div className="brush-row"><div className="brush-label"><span className="brush-dot"/><span>FIRÇA</span><span className="mono">{brush}px</span></div><input type="range" min="10" max="42" value={brush} onChange={e => { const size = Number(e.target.value); setBrush(size); if (canvasRef.current) canvasRef.current.getContext('2d')!.lineWidth = size }} aria-label="Fırça kalınlığı" /><button onClick={clear} className="clear-button"><RotateCcw size={14}/>Temizle</button></div>
          <div className="draw-footer"><span className="draw-note">{loading ? 'Ağ çizimini inceliyor…' : 'Tahmin, çizdikçe güncellenir'}</span><span className="draw-latency">{result ? `${result.inference_ms.toFixed(0)} ms` : 'canlı analiz'}</span></div>
          {error && <div className="error-message">{error}{!connected && <span> Backend'i başlat: <code>uvicorn backend.main:app --reload</code></span>}</div>}
        </article>

        <section className="right-column">
          <article className="panel prediction-panel"><div className="panel-head"><div className="panel-title"><div><h2>Ağın tahmini</h2><p>Olasılığı en yüksek sınıflar</p></div></div><span className="result-badge">{result ? 'GÜNCEL' : 'ÇİZİM BEKLENİYOR'}</span></div><div className={`prediction-feature ${result ? 'has-result' : ''}`}><div><span className="prediction-caption">İLK TAHMİN</span><strong>{result?.prediction ?? '—'}</strong></div><div className="confidence-value">{result ? `${(result.confidence * 100).toFixed(1)}%` : '—'}</div></div><div className="probability-list">{top.length ? top.slice(0, 4).map((item, i) => <div className="probability-row" key={item.label}><span className={`rank rank-${i + 1}`}>{String(i + 1).padStart(2, '0')}</span><span className="prob-name">{item.label}</span><div className="prob-track"><div className={`prob-fill fill-${i + 1}`} style={{ width: `${Math.max(3, item.confidence * 100)}%` }}/></div><span className="prob-num">{(item.confidence * 100).toFixed(1)}%</span></div>) : <div className="empty-bars">{['—','—','—'].map((v,i)=><div key={i} className="empty-bar"><span>{v}</span><i/></div>)}</div>}</div><div className="prediction-foot"><span><i/> {result ? `${result.inference_ms.toFixed(0)} ms işlem süresi` : 'Sonuç çizdikçe güncellenir'}</span></div></article>

          <article className="panel neural-panel"><div className="panel-head"><div className="panel-title"><div><h2>Katman aktivasyonları</h2><p>İç temsiller · girişten çıkışa</p></div></div><span className="layer-count">3 CONV + FC</span></div><div className="tab-row"><button onClick={()=>setActiveTab('network')} className={activeTab==='network'?'active':''}>Ağ bağlantıları</button><button onClick={()=>setActiveTab('maps')} className={activeTab==='maps'?'active':''}>Özellik haritaları</button><span className="tab-live"><i/>{loading?'HESAPLANIYOR':result?'CANLI':'BEKLEMEDE'}</span></div>{activeTab==='maps' ? <div className="layers-list">{(result?.feature_maps ?? [
            {name:'stem',label:'Kenarlar & çizgiler',shape:'28×28 · 32 filtre',maps:[]},
            {name:'stage2',label:'Basit şekiller',shape:'14×14 · 64 filtre',maps:[]},
            {name:'stage3',label:'Şekil birleşimleri',shape:'7×7 · 128 filtre',maps:[]},
          ]).map((layer,i)=><div className="layer-row" key={layer.name}><div className="layer-meta"><span className="layer-swatch" style={{background:LAYER_COLORS[i]}}/><div><strong>{layer.label}</strong><span>{layer.shape}</span></div></div><div className="layer-maps">{layer.maps.length ? layer.maps.slice(0, 8).map(map=><FeatureTile map={map} color={LAYER_COLORS[i]} key={map.name}/>) : Array.from({length:8},(_,j)=><div className="feature-tile idle" key={j}><div className="tile-grid" style={{'--tile-color':LAYER_COLORS[i]} as CSSProperties}>{Array.from({length:64},(_,k)=><i key={k} style={{opacity:((j*7+k*3)%9)/55}}/>)}</div><span>F{String(j+1).padStart(2,'0')}</span></div>)}</div><div className="layer-arrow"><ArrowDown size={12}/></div></div>)}</div> : <NetworkGraph result={result}/>}<div className="neural-foot"><span><span className="pulse-dot"/> Her çizgide güncellenir</span><span className="mono">RELU → POOL → SOFTMAX</span></div></article>
        </section>
      </section>

      <footer className="model-meta"><div><span>MODEL PARAMETRELERİ</span><strong>1.083.540</strong><small>öğrenilebilir parametre</small></div><div><span>SINIF SAYISI</span><strong>20</strong><small>Quick, Draw! kategorisi</small></div><div><span>EĞİTİM VERİSİ</span><strong>40.000</strong><small>çizim · 20 sınıf</small></div><a className="powered-link" href="https://quickdraw.withgoogle.com/data" target="_blank" rel="noreferrer">Veri kümesi <ArrowUpRight size={13}/></a></footer>
      <div className="bottom-note">MAKİNE ÖĞRENMESİNİ GÖRÜNÜR KIL <span>✳</span> HER ÇİZGİ BİR İPUCU</div>
    </main>
  </div>
}

export default App

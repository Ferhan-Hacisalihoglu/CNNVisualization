import { useCallback, useEffect, useRef, useState } from 'react'
import type { CSSProperties, PointerEvent as ReactPointerEvent } from 'react'
import { Activity, ArrowDown, ArrowUpRight, Check, ChevronDown, CircleHelp, Layers3, Maximize2, RotateCcw, Sparkles, WandSparkles, Zap } from 'lucide-react'

type FeatureMap = { name: string; values: number[][] }
type Layer = { name: string; label: string; shape: string; maps: FeatureMap[] }
type Prediction = { label: string; confidence: number }
type Result = { prediction: string; confidence: number; predictions: Prediction[]; class_probabilities: number[]; layer_activations: Record<string, number[]>; feature_maps: Layer[]; inference_ms: number }

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const SAMPLES = ['cat', 'dog', 'house', 'tree', 'car', 'bicycle', 'flower', 'sun', 'fish', 'bird', 'apple', 'airplane', 'cup', 'chair', 'clock', 'umbrella', 'moon', 'star', 'guitar', 'face']
const LAYER_COLORS = ['#c7f26b', '#71dbbd', '#8f9fff', '#f2ad7e']

function FeatureTile({ map, color }: { map: FeatureMap; color: string }) {
  return <div className="feature-tile"><div className="tile-grid" style={{ '--tile-color': color } as CSSProperties}>{map.values.flatMap((row, y) => row.map((v, x) => <i key={`${x}-${y}`} style={{ opacity: Math.min(.96, .08 + v * .88) }} />))}</div><span>{map.name}</span></div>
}

function NetworkGraph({ result }: { result: Result | null }) {
  const xs = [40, 168, 296, 424, 552, 680, 812]
  const columns = [8, 8, 8, 8, 8, 8, 20]
  const titles = ['GİRİŞ · 784 PX', 'STEM · 32', 'STAGE 2 · 64', 'STAGE 3 · 96', 'STAGE 4 · 128', 'DENSE · 128', 'ÇIKIŞ · 20']
  const activations = [
    Array.from({ length: 8 }, () => .28),
    result?.layer_activations.stem ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.stage2 ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.stage3 ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.stage4 ?? Array.from({ length: 8 }, () => .08),
    result?.layer_activations.classifier ?? Array.from({ length: 8 }, () => .08),
    result?.class_probabilities ?? Array.from({ length: 20 }, () => .015),
  ]
  const ys = (column: number, index: number) => column === 6 ? 26 + index * 13.6 : 76 + index * 31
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
      const radius = column === 6 ? 4.4 : 9
      return <g key={`${column}-${index}`} className="graph-neuron" style={{ '--neuron-color': LAYER_COLORS[Math.min(column, 3)] } as CSSProperties}>
        {column === 6 && <title>{SAMPLES[index]} · {((result?.class_probabilities[index] ?? 0) * 100).toFixed(1)}%</title>}
        <circle cx={xs[column]} cy={ys(column, index)} r={radius} style={{ opacity: .26 + Math.min(.74, value * 1.2) }} />
        {column > 0 && column < 6 && <text x={xs[column]} y={ys(column, index) + 2.5} textAnchor="middle">{String(index + 1).padStart(2, '0')}</text>}
      </g>
    }))}
  </svg><div className="graph-legend"><span><i className="legend-neuron"/> Nöron aktivasyonu</span><span>28 × 28 GİRİŞ <b>→</b> 4 KONVOLÜSYON KATMANI <b>→</b> 20 SINIF</span></div></div>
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
      <div className="top-right"><span className={`api-state ${connected ? 'is-online' : ''}`}><i />{connected ? 'API hazır' : 'API bekleniyor'}</span><button className="avatar">NC</button></div>
    </header>

    <main id="top" className="main-content">
      <section className="intro-row"><div><div className="eyebrow"><Sparkles size={12} /> BİR ŞEYLER ÇİZ</div><h1>Bir çizgiyle başla<span className="lime">.</span></h1><p className="intro-copy">Bir şekil çiz. Sinir ağının onu nasıl gördüğünü, katman katman keşfet.</p></div><div className="model-pill"><div className="model-icon"><Activity size={16}/></div><div><span className="pill-label">AKTİF MODEL</span><strong>Quick Draw CNN <ChevronDown size={13}/></strong></div></div></section>

      <section className="workspace">
        <article className="panel draw-panel">
          <div className="panel-head"><div className="panel-title"><span className="step-index">01</span><div><h2>Çizim alanı</h2><p>28 × 28 piksel giriş</p></div></div><button className="small-icon" title="Tam ekran"><Maximize2 size={15}/></button></div>
          <div className="canvas-shell"><div className="canvas-corner top-left"/><div className="canvas-corner top-right"/><div className="canvas-corner bottom-left"/><div className="canvas-corner bottom-right"/><canvas ref={canvasRef} width={560} height={560} onPointerDown={startDraw} onPointerMove={draw} onPointerUp={stopDraw} onPointerCancel={stopDraw} onPointerLeave={stopDraw} aria-label="Çizim panosu" />{!hasDrawing && <div className="canvas-hint"><span className="hint-orbit"><WandSparkles size={21}/></span><span>Buraya çiz</span><small>Bir şekil seç veya kalemle başla</small></div>}<div className="canvas-grid" /></div>
          <div className="brush-row"><div className="brush-label"><span className="brush-dot"/><span>FIRÇA</span><span className="mono">{brush}px</span></div><input type="range" min="10" max="42" value={brush} onChange={e => { const size = Number(e.target.value); setBrush(size); if (canvasRef.current) canvasRef.current.getContext('2d')!.lineWidth = size }} aria-label="Fırça kalınlığı" /><button onClick={clear} className="clear-button"><RotateCcw size={14}/>Temizle <kbd>C</kbd></button></div>
          <div className="draw-footer"><span className="draw-note"><Zap size={13}/>{loading ? 'Ağ çizimini inceliyor…' : 'Çizdikçe gerçek zamanlı analiz'}</span><span className="draw-latency">{result ? `${result.inference_ms.toFixed(0)} ms` : '300 ms aralıklarla'}</span></div>
          {error && <div className="error-message">{error}{!connected && <span> Backend'i başlat: <code>uvicorn backend.main:app --reload</code></span>}</div>}
          <div className="suggestions"><span className="suggestion-label">DENEMEK İÇİN</span><div className="suggestion-list">{SAMPLES.slice(0, 6).map((item, index) => <span className="suggestion-chip" key={item}><b>{['◒','⌁','⌂','♧','▱','◇'][index]}</b>{item}</span>)}</div></div>
        </article>

        <section className="right-column">
          <article className="panel prediction-panel"><div className="panel-head"><div className="panel-title"><span className="step-index">02</span><div><h2>Ağın tahmini</h2><p>En yüksek olasılıklı sonuçlar</p></div></div><span className="result-badge">{result ? 'ANALİZ TAMAMLANDI' : 'SONUÇ BEKLENİYOR'}</span></div><div className={`prediction-feature ${result ? 'has-result' : ''}`}><div className="prediction-spark"><Sparkles size={18}/></div><div><span className="prediction-caption">EN YAKIN EŞLEŞME</span><strong>{result?.prediction ?? 'Henüz çizim yok'}</strong></div><div className="confidence-value">{result ? `${(result.confidence * 100).toFixed(1)}%` : '—'}</div></div><div className="probability-list">{top.length ? top.slice(0, 4).map((item, i) => <div className="probability-row" key={item.label}><span className={`rank rank-${i + 1}`}>{String(i + 1).padStart(2, '0')}</span><span className="prob-name">{item.label}</span><div className="prob-track"><div className={`prob-fill fill-${i + 1}`} style={{ width: `${Math.max(3, item.confidence * 100)}%` }}/></div><span className="prob-num">{(item.confidence * 100).toFixed(1)}%</span></div>) : <div className="empty-bars">{['—','—','—'].map((v,i)=><div key={i} className="empty-bar"><span>{v}</span><i/></div>)}</div>}</div><div className="prediction-foot"><span><i/> {result ? `${result.inference_ms.toFixed(0)} ms işlem süresi` : 'Çizimin analiz edilmeyi bekliyor'}</span><button title="Model bilgisi"><CircleHelp size={14}/></button></div></article>

          <article className="panel neural-panel"><div className="panel-head"><div className="panel-title"><span className="step-index">03</span><div><h2>Sinir ağı</h2><p>Aktivasyonlar çiziminle birlikte ilerliyor</p></div></div><button className="layer-count"><span/>4 KATMAN</button></div><div className="tab-row"><button onClick={()=>setActiveTab('network')} className={activeTab==='network'?'active':''}>Ağ bağlantıları</button><button onClick={()=>setActiveTab('maps')} className={activeTab==='maps'?'active':''}>Özellik haritaları</button><span className="tab-live"><i/>{loading?'ANALİZ EDİLİYOR':result?'CANLI':'HAZIR'}</span></div>{activeTab==='maps' ? <div className="layers-list">{(result?.feature_maps ?? [
            {name:'stem',label:'Kenarlar & çizgiler',shape:'28×28 · 32 filtre',maps:[]},
            {name:'stage2',label:'Basit şekiller',shape:'14×14 · 64 filtre',maps:[]},
            {name:'stage3',label:'Parça birleşimleri',shape:'7×7 · 96 filtre',maps:[]},
            {name:'stage4',label:'Nesne ipuçları',shape:'3×3 · 128 filtre',maps:[]},
          ]).map((layer,i)=><div className="layer-row" key={layer.name}><div className="layer-meta"><span className="layer-swatch" style={{background:LAYER_COLORS[i]}}/><div><strong>{layer.label}</strong><span>{layer.shape}</span></div></div><div className="layer-maps">{layer.maps.length ? layer.maps.slice(0, 8).map(map=><FeatureTile map={map} color={LAYER_COLORS[i]} key={map.name}/>) : Array.from({length:8},(_,j)=><div className="feature-tile idle" key={j}><div className="tile-grid" style={{'--tile-color':LAYER_COLORS[i]} as CSSProperties}>{Array.from({length:64},(_,k)=><i key={k} style={{opacity:((j*7+k*3)%9)/55}}/>)}</div><span>F{String(j+1).padStart(2,'0')}</span></div>)}</div><div className="layer-arrow"><ArrowDown size={12}/></div></div>)}</div> : <NetworkGraph result={result}/>}<div className="neural-foot"><span><span className="pulse-dot"/> Her çizgide güncellenir</span><span className="mono">RELU → POOL → SOFTMAX</span></div></article>
        </section>
      </section>

      <footer className="bottom-row"><div className="stats-strip"><div className="stat-item"><span className="stat-icon"><Activity size={14}/></span><span><small>MİMARİ</small><strong>4× Conv + FC</strong></span></div><span className="stat-separator"/><div className="stat-item"><span className="stat-icon green"><Check size={14}/></span><span><small>EĞİTİM DOĞRULUĞU</small><strong>%92.5</strong></span></div><span className="stat-separator"/><div className="stat-item"><span className="stat-icon purple"><Layers3 size={14}/></span><span><small>EĞİTİM SETİ</small><strong>80 bin çizim</strong></span></div></div><a className="powered-link" href="https://quickdraw.withgoogle.com/data" target="_blank" rel="noreferrer">Google Quick, Draw! verisi <ArrowUpRight size={13}/></a></footer>
      <div className="bottom-note">MAKİNE ÖĞRENMESİNİ GÖRÜNÜR KIL <span>✳</span> HER ÇİZGİ BİR İPUCU</div>
    </main>
  </div>
}

export default App

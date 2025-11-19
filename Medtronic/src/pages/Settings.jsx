import { useEffect, useState, useRef } from 'react'
import styles from './Settings.module.css'
import { getUserProfile, getSessions, getDistractionEvents, getScaleResponses } from '../utils/storage'
import UserProfileModal from '../components/UserProfileModal.jsx'

export default function Settings() {
  const [health, setHealth] = useState({ ok:false, has_key:false })
  const [proxy, setProxy] = useState({ ok:false, status:null })
  const [stats, setStats] = useState({ ok:false, chunk_count:0, file_count:0, dim:0, faiss:false })
  const [reindex, setReindex] = useState({ running:false, total:0, done:0, last:'', errors:0 })
  const [ragLast, setRagLast] = useState({ rag_used:false, source_count:0, time:0 })
  const [keyInput, setKeyInput] = useState('')
  const [keySaved, setKeySaved] = useState(false)
  const [streamOn, setStreamOn] = useState(() => { try { return (localStorage.getItem('trae_stream_mode')||'on')==='on' } catch { return true } })
  const [recoAutoOn, setRecoAutoOn] = useState(() => { try { return (localStorage.getItem('trae_reco_auto')||'on')==='on' } catch { return true } })
  const [ttsOk, setTtsOk] = useState(null)
  const [profile, setProfile] = useState(() => { try { return getUserProfile() } catch { return null } })
  const [profileVisible, setProfileVisible] = useState(false)
  const [mcpReco, setMcpReco] = useState(null)
  const [mcpErr, setMcpErr] = useState('')
  const [mcpLoading, setMcpLoading] = useState(false)
  const [mcpCtx, setMcpCtx] = useState(null)
  const [mcpReqText, setMcpReqText] = useState('')
  
  const host = (typeof window !== 'undefined' && window.location && window.location.hostname) ? window.location.hostname : 'localhost'
  const proto = (typeof window !== 'undefined' && window.location && window.location.protocol === 'https:') ? 'https' : 'http'
  const pollerRef = useRef(null)
  const inFlightRef = useRef(false)

  const loadAll = async () => {
    if (inFlightRef.current) return
    inFlightRef.current = true
    try {
      const h = await fetch(`${proto}://${host}:8009/health`).then(r=>r.json()).catch(()=>({ ok:false }))
      setHealth(h||{ ok:false })
    } catch {}
    try {
      const p = await fetch(`${proto}://${host}:8009/proxy-check`).then(r=>r.json()).catch(()=>({ ok:false }))
      setProxy(p||{ ok:false })
    } catch {}
    try {
      const s = await fetch(`${proto}://${host}:8009/kb/stats`).then(r=>r.json()).catch(()=>({ ok:false }))
      setStats(s||{ ok:false })
    } catch {}
    try {
      const r = await fetch(`${proto}://${host}:8009/kb/reindex/status`).then(r=>r.json()).catch(()=>({ ok:false }))
      setReindex((r&&r.status)||{ running:false })
    } catch {}
    try {
      const last = await fetch(`${proto}://${host}:8009/kb/rag-last`).then(r=>r.json()).catch(()=>({ ok:false }))
      setRagLast(last||{})
    } catch {}
    try { setProfile(getUserProfile()) } catch {}
    
    inFlightRef.current = false
  }

  useEffect(() => { loadAll(); if (!pollerRef.current) { pollerRef.current = setInterval(loadAll, 5000) } return () => { try { clearInterval(pollerRef.current) } catch {} } }, [])

  const saveKey = async () => {
    try {
      const r = await fetch(`${proto}://${host}:8009/set-key`, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ key: keyInput }) })
      const j = await r.json().catch(()=>({ ok:false }))
      if (j && j.ok) { setKeySaved(true); setTimeout(()=>setKeySaved(false), 1200); loadAll() }
    } catch {}
  }

  const toggleStream = () => {
    const next = !streamOn
    setStreamOn(next)
    try { localStorage.setItem('trae_stream_mode', next ? 'on' : 'off') } catch {}
  }

  const toggleRecoAuto = () => {
    const next = !recoAutoOn
    setRecoAutoOn(next)
    try { localStorage.setItem('trae_reco_auto', next ? 'on' : 'off') } catch {}
  }

  const startReindex = async (force) => {
    try {
      const r = await fetch(`${proto}://${host}:8009/kb/reindex/start`, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ force_all: !!force }) })
      const j = await r.json().catch(()=>({ ok:false }))
      if (j && j.ok) { setReindex(j.status||{}); loadAll() }
    } catch {}
  }

  const testTTS = async () => {
    try {
      const host = (typeof window !== 'undefined' && window.location && window.location.hostname) ? window.location.hostname : 'localhost'
      const wsProto = (typeof window !== 'undefined' && window.location && window.location.protocol === 'https:') ? 'wss' : 'ws'
      const ws = new WebSocket(`${wsProto}://${host}:8008`)
      ws.onopen = () => { setTtsOk(true); try { ws.close() } catch {} }
      ws.onerror = () => { setTtsOk(false) }
      setTimeout(() => { try { ws.close() } catch {} }, 1500)
    } catch { setTtsOk(false) }
  }

  const testMCPReco = async () => {
    try {
      setMcpLoading(true)
      setMcpErr('')
      setMcpReco(null)
      const sessions = getSessions() || []
      const distracts = getDistractionEvents() || []
      const recent7 = sessions.filter(s=>{ const d = new Date(s.date); const now = new Date(); return (now - d) < 7*24*3600*1000 })
      const streak = (()=>{ const days = new Set(sessions.map(s=>s.date)); let c=0; for(let i=0;i<30;i++){ const d = new Date(); d.setDate(d.getDate()-i); const k = `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`; if (days.has(k)) c++; else break } return c })()
      const avgDistr = (()=>{ const now = Date.now(); const recent = distracts.filter(e=> (now-(e.ts||now)) < 7*24*3600*1000 ); return recent.length/Math.max(1,recent7.length) })()
      const scales = getScaleResponses() || []
      const latest = scales.length ? scales[scales.length-1] : null
      const latestVals = latest ? (latest.answers||[]).map(a=>Number(a.value)||0) : []
      const sums = new Array(5).fill(0), counts = new Array(5).fill(0)
      for (const r0 of scales.slice(-30)) { const ans=r0.answers||[]; for(let i=0;i<Math.min(5, ans.length);i++){ const v=Number(ans[i].value)||0; if(v>0){ sums[i]+=v; counts[i]++ } } }
      const overall = sums.map((s,i)=> counts[i]? Math.round((s/counts[i])*10)/10 : 0)
      let base = 3
      if ((profile?.meditationExperience||'beginner')==='beginner') base -= 1
      if (avgDistr > 3) base -= 1
      if (streak >= 5) base += 1
      const difficulty = Math.max(1, Math.min(5, base))
      setMcpCtx({ profile: profile||{}, signals: { streak, avg_distractions: avgDistr, bad_mood: false, radar_latest: latestVals, radar_overall: overall }, difficulty })
      const r = await fetch(`${proto}://${host}:8009/mcp/call`, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ method:'mcp.get_today_recommendation', params:{ streak, avg_distractions: avgDistr, bad_mood: false, radar_latest: latestVals, radar_overall: overall } }) })
      if (!r.ok) { setMcpErr(`HTTP ${r.status}`); return }
      const j = await r.json().catch(()=>({ ok:false }))
      if (j && j.ok && j.result) { setMcpReco(j.result); try { setMcpReqText(JSON.stringify(j.result.request||{}, null, 2)) } catch {} } else { setMcpErr('调用失败') }
    } catch { setMcpErr('网络错误') }
    finally { setMcpLoading(false) }
  }

  

  

  const topK = (() => { try { const v = parseInt(localStorage.getItem('trae_top_k')||'0'); return Number.isFinite(v) ? Math.min(6, Math.max(0, v)) : 0 } catch { return 0 } })()

  return (
    <div className={styles.wrap}>
      <h3 className={styles.title}>后端状态与设置</h3>
      <div className={styles.grid}>
        <div className={styles.card}>
          <div className={styles.cardTitle}>代理健康</div>
          <div className={styles.row}>状态：{health.ok ? '正常' : '异常'}</div>
          <div className={styles.row}>密钥：{health.has_key ? '已设置' : '未设置'}</div>
          <div className={styles.row}>DeepSeek：{proxy && proxy.ok ? `正常 · ${proxy.info?.status||200}` : '异常'}</div>
        </div>
        <div className={styles.card}>
          <div className={styles.cardTitle}>知识库</div>
          <div className={styles.row}>段：{stats.chunk_count} · 文件：{stats.file_count} · 维：{stats.dim} · FAISS：{stats.faiss?'是':'否'}</div>
          <div className={styles.row}>向量化：{reindex.running ? `进行中 · 总计 ${reindex.total} · 已完成 ${reindex.done} · 最近 ${reindex.last} · 错误 ${reindex.errors}` : '空闲'}</div>
          <div className={styles.row}>检索片段：{topK}</div>
        </div>
        <div className={styles.card}>
          <div className={styles.cardTitle}>生成设置</div>
          <div className={styles.row}>流式：{streamOn ? '开启' : '关闭'}</div>
          <div className={styles.row}><button className={styles.btn} onClick={toggleStream}>{streamOn?'关闭流式':'开启流式'}</button></div>
          <div className={styles.row}>推荐弹窗：{recoAutoOn ? '自动' : '手动'}</div>
          <div className={styles.row}><button className={styles.btn} onClick={toggleRecoAuto}>{recoAutoOn?'设为手动':'设为自动'}</button></div>
        </div>
        <div className={styles.card}>
          <div className={styles.cardTitle}>TTS</div>
          <div className={styles.row}>后端：{ttsOk===null ? '未知' : (ttsOk ? '正常' : '异常')}</div>
          <div className={styles.row}><button className={styles.btn} onClick={testTTS}>测试 TTS 后端</button></div>
        </div>
        <div className={styles.card}>
          <div className={styles.cardTitle}>操作</div>
          <div className={styles.row}><input className={styles.input} type="password" value={keyInput} onChange={e=>setKeyInput(e.target.value)} placeholder="DeepSeek API Key" /></div>
          <div className={styles.row}><button className={styles.btn} onClick={saveKey}>保存密钥</button>{keySaved && (<span className={styles.hint}>已保存</span>)}</div>
          <div className={styles.row}><button className={styles.btn} onClick={()=>startReindex(false)}>{reindex.running?'向量化中…':'批量向量化'}</button></div>
          <div className={styles.row}><button className={styles.btn} onClick={()=>startReindex(true)}>强制重建索引</button></div>
        </div>
        <div className={styles.card}>
          <div className={styles.cardTitle}>MCP 提示词测试</div>
          <div className={styles.row}><button className={styles.btn} onClick={testMCPReco}>获取今日两条推荐</button></div>
          {mcpLoading && (<div className={styles.row} style={{ color:'rgba(236,246,255,0.85)' }}>正在获取…</div>)}
          {mcpErr && (<div className={styles.row} style={{ color:'#ffd6d6' }}>{mcpErr}</div>)}
          {mcpReco && Array.isArray(mcpReco.recommendations) && (
            <div className={styles.row}>
              {mcpReco.recommendations.slice(0,2).map((it, idx)=> (
                <div key={idx} style={{ marginBottom:'.6rem', padding:'.5rem', border:'1px solid rgba(200,230,255,0.28)', borderRadius:'.75rem', background:'rgba(255,255,255,0.12)' }}>
                  <div style={{ fontWeight:600, color:'rgba(236,246,255,0.95)' }}>{it.title || it.cardId}</div>
                  <div style={{ fontSize:'.85rem', color:'rgba(220,235,255,0.9)' }}>{it.desc || ''} · 难度 {it.difficulty} · 时长 {it.minutes} 分</div>
                  <textarea readOnly rows={3} value={it.prompt || ''} style={{ width:'100%', marginTop:'.4rem', resize:'vertical' }} />
                </div>
              ))}
              {(mcpReco.context || mcpCtx) && (
                <div style={{ marginTop:'.6rem', padding:'.5rem', border:'1px solid rgba(200,230,255,0.28)', borderRadius:'.75rem', background:'rgba(255,255,255,0.12)' }}>
                  <div style={{ fontWeight:600, color:'rgba(236,246,255,0.95)' }}>注入信息</div>
                  {(() => { const c = mcpReco.context || mcpCtx; return (
                    <>
                      <div style={{ fontSize:'.85rem', color:'rgba(220,235,255,0.9)' }}>难度：{c.difficulty}</div>
                      <div style={{ fontSize:'.85rem', color:'rgba(220,235,255,0.9)' }}>连续练习天数：{c.signals?.streak}</div>
                      <div style={{ fontSize:'.85rem', color:'rgba(220,235,255,0.9)' }}>近7天分心均值：{c.signals?.avg_distractions}</div>
                      {Array.isArray(c.signals?.radar_latest) && c.signals.radar_latest.length>0 && (
                        <div style={{ fontSize:'.85rem', color:'rgba(220,235,255,0.9)' }}>雷达最近：{c.signals.radar_latest.join('，')}</div>
                      )}
                      {Array.isArray(c.signals?.radar_overall) && c.signals.radar_overall.length>0 && (
                        <div style={{ fontSize:'.85rem', color:'rgba(220,235,255,0.9)' }}>雷达均值：{c.signals.radar_overall.join('，')}</div>
                      )}
                      <div style={{ fontSize:'.85rem', color:'rgba(220,235,255,0.9)' }}>情绪低落：{String(c.signals?.bad_mood)}</div>
                      <div style={{ fontSize:'.85rem', color:'rgba(220,235,255,0.9)' }}>画像：经验 {c.profile?.experience} · 偏好 {(c.profile?.preferredStyles||[]).join('、')} · 压力 {c.profile?.stressLevel} · 睡眠 {c.profile?.sleepQuality} · 注意力 {c.profile?.focusSelfRating} · 时长 {c.profile?.availableMinutes} 分 · 知识库 {c.profile?.kbEnabled ? '启用' : '未启用'}</div>
                    </>
                  ) })()}
                </div>
              )}
            </div>
          )}
        </div>
        <div className={styles.card}>
          <div className={styles.cardTitle}>用户画像</div>
          <div className={styles.row}>经验：{(profile&&profile.meditationExperience)||'未设置'}</div>
          <div className={styles.row}>偏好：{(profile&&Array.isArray(profile.preferredStyles)&&profile.preferredStyles.length>0)?profile.preferredStyles.join('、'):'未设置'}</div>
          <div className={styles.row}>压力：{(profile&&profile.stressLevel)!=null?profile.stressLevel:'未设置'}</div>
          <div className={styles.row}>睡眠：{(profile&&profile.sleepQuality)!=null?profile.sleepQuality:'未设置'}</div>
          <div className={styles.row}>注意力：{(profile&&profile.focusSelfRating)!=null?profile.focusSelfRating:'未设置'}</div>
          <div className={styles.row}>可用时长：{(profile&&profile.availableMinutes)!=null?`${profile.availableMinutes} 分钟`:'未设置'}</div>
          <div className={styles.row}>知识库：{(profile&&profile.kbEnabled)?'启用':'未启用'}</div>
          <div className={styles.row}><button className={styles.btn} onClick={()=>setProfileVisible(true)}>编辑画像</button></div>
        </div>
        
      </div>
      {profileVisible && (
        <UserProfileModal visible={profileVisible} onClose={(p)=>{ setProfileVisible(false); try { setProfile(getUserProfile()) } catch {} }} />
      )}
      <div className={styles.grid}>
        <div className={styles.card}>
          <div className={styles.cardTitle}>MCP 输出详情</div>
          <div className={styles.row}><button className={styles.btn} onClick={testMCPReco}>刷新</button></div>
          {mcpReqText && (
            <div className={styles.row}>
              <textarea readOnly rows={8} value={mcpReqText} style={{ width:'100%', resize:'vertical' }} />
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
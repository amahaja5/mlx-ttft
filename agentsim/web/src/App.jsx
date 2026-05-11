import React, { useState, useEffect, useRef, useCallback } from 'react'
import Markdown from 'react-markdown'
import useAutoSpeech from './useAutoSpeech'

function stripMarkdown(md) {
  return md
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/(\*{1,3}|_{1,3})(.+?)\1/g, '$2')
    .replace(/~~(.+?)~~/g, '$1')
    .replace(/`{1,3}[^`]*`{1,3}/g, '')
    .replace(/^\s*[-*+]\s+/gm, '')
    .replace(/^\s*\d+\.\s+/gm, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, '$1')
    .replace(/^>\s+/gm, '')
    .replace(/^---+$/gm, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

function ConfirmModal({ message, onConfirm, onCancel }) {
  useEffect(() => {
    function onKey(e) { if (e.key === 'Escape') onCancel() }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onCancel])

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="modal-msg" onClick={onCancel}>
      <div className="modal-box" onClick={e => e.stopPropagation()}>
        <p id="modal-msg" className="modal-msg">{message}</p>
        <div className="modal-actions">
          <button type="button" className="modal-btn modal-btn-ghost" onClick={onCancel}>Cancel</button>
          <button type="button" className="modal-btn modal-btn-danger" onClick={onConfirm} autoFocus>Delete</button>
        </div>
      </div>
    </div>
  )
}

function IconNewChat() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden>
      <path d="M12 5v14M5 12h14" />
    </svg>
  )
}

function IconSend() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden>
      <path
        fillRule="evenodd"
        clipRule="evenodd"
        d="M12 2.25c-5.385 0-9.75 4.365-9.75 9.75s4.365 9.75 9.75 9.75 9.75-4.365 9.75-9.75S17.385 2.25 12 2.25zm.53 5.47a.75.75 0 00-1.06 0l-3 3a.75.75 0 101.06 1.06l1.72-1.72v6.69a.75.75 0 001.5 0v-6.69l1.72 1.72a.75.75 0 101.06-1.06l-3-3z"
      />
    </svg>
  )
}

function IconMic() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
      <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
      <line x1="12" y1="19" x2="12" y2="22" />
    </svg>
  )
}

function IconTrash() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <polyline points="3 6 5 6 21 6" />
      <path d="M19 6l-1 14H6L5 6" />
      <path d="M10 11v6M14 11v6" />
      <path d="M9 6V4h6v2" />
    </svg>
  )
}

function IconSpeaker() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
      <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
      <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
    </svg>
  )
}

function IconSpeakerOff() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
      <line x1="23" y1="9" x2="17" y2="15" />
      <line x1="17" y1="9" x2="23" y2="15" />
    </svg>
  )
}

function IconMicOff() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <line x1="2" y1="2" x2="22" y2="22" />
      <path d="M18.89 13.23A7.12 7.12 0 0 0 19 12v-2" />
      <path d="M5 10v2a7 7 0 0 0 12 5" />
      <path d="M15 9.34V5a3 3 0 0 0-5.68-1.33" />
      <path d="M9 9v3a3 3 0 0 0 5.12 2.12" />
      <line x1="12" y1="19" x2="12" y2="22" />
    </svg>
  )
}

const TTS_MODE = import.meta.env.VITE_TTS_MODE || 'backend'

function App(){
  const [connected, setConnected] = useState(false)
  const [connecting, setConnecting] = useState(false)
  const [sessions, setSessions] = useState({})
  const [chat, setChat] = useState([])
  const [input, setInput] = useState('')
  const [conversations, setConversations] = useState([])
  const [activeConv, setActiveConv] = useState(null)
  const [isSending, setIsSending] = useState(false)
  const [scenarioLabel, setScenarioLabel] = useState('scenario template')
  const [speechEnabled, setSpeechEnabled] = useState(true)
  const [ttsEnabled, setTtsEnabled] = useState(true)
  const [ttsReady, setTtsReady] = useState(TTS_MODE === 'backend')
  const [ttsPlaying, setTtsPlaying] = useState(false)
  const [deleteTarget, setDeleteTarget] = useState(null)
  const chatRef = useRef(null)
  const isSendingRef = useRef(false)
  const activeConvRef = useRef(activeConv)
  activeConvRef.current = activeConv
  const ttsEnabledRef = useRef(ttsEnabled)
  ttsEnabledRef.current = ttsEnabled
  const ttsWorkerRef = useRef(null)
  const ttsCtxRef = useRef(null)
  const ttsScheduledRef = useRef([])
  const ttsQueueRef = useRef([])
  const ttsDoneRef = useRef(false)

  const { speechStatus } = useAutoSpeech({
    onTranscript: (text) => {
      if (isSendingRef.current) {
        setInput(prev => (prev ? prev + ' ' + text : text))
      } else {
        sendMessage(text)
      }
    },
    enabled: connected && speechEnabled && !ttsPlaying,
  })

  const ttsNextTimeRef = useRef(0)
  const ttsEndTimerRef = useRef(null)

  function ensureTtsCtx() {
    let ctx = ttsCtxRef.current
    if (!ctx || ctx.state === 'closed') {
      ctx = new AudioContext()
      ttsCtxRef.current = ctx
    } else if (ctx.state === 'suspended') {
      ctx.resume()
    }
    return ctx
  }

  function drainTtsQueue() {
    const ctx = ttsCtxRef.current
    if (!ctx || ctx.state === 'closed') return
    while (ttsQueueRef.current.length > 0) {
      const { audio, sampleRate } = ttsQueueRef.current.shift()
      const buffer = ctx.createBuffer(1, audio.length, sampleRate)
      buffer.getChannelData(0).set(audio)
      const source = ctx.createBufferSource()
      source.buffer = buffer
      source.connect(ctx.destination)
      const startAt = Math.max(ctx.currentTime, ttsNextTimeRef.current)
      ttsNextTimeRef.current = startAt + buffer.duration
      source.start(startAt)
      ttsScheduledRef.current.push(source)
    }
    if (ttsDoneRef.current) {
      clearTimeout(ttsEndTimerRef.current)
      const remaining = ttsNextTimeRef.current - ctx.currentTime
      const delayMs = Math.max(0, remaining * 1000) + 300
      ttsEndTimerRef.current = setTimeout(() => setTtsPlaying(false), delayMs)
    }
  }

  // TTS worker lifecycle (frontend mode only)
  useEffect(() => {
    if (TTS_MODE !== 'frontend') return
    const worker = new Worker(
      new URL('./ttsWorker.js', import.meta.url),
      { type: 'module' },
    )
    worker.onmessage = ({ data }) => {
      if (data.type === 'status' && data.status === 'ready') setTtsReady(true)
      if (data.type === 'audio-chunk') {
        ttsQueueRef.current.push({ audio: data.audio, sampleRate: data.sampleRate })
        drainTtsQueue()
      }
      if (data.type === 'audio-done') {
        ttsDoneRef.current = true
        drainTtsQueue()
      }
      if (data.type === 'error') { console.error('[tts]', data.error); setTtsPlaying(false) }
    }
    const modelId = import.meta.env.VITE_TTS_MODEL_ID || 'onnx-community/Kokoro-82M-v1.0-ONNX'
    const dtype = import.meta.env.VITE_TTS_DTYPE || 'q8'
    worker.postMessage({ type: 'load', modelId, dtype })
    ttsWorkerRef.current = worker
    return () => {
      worker.terminate()
      ttsWorkerRef.current = null
      ttsCtxRef.current?.close().catch(() => {})
      ttsCtxRef.current = null
    }
  }, [])

  function playBackendAudio(base64Wav, sampleRate) {
    if (!base64Wav) return
    stopTts()
    const ctx = ensureTtsCtx()

    const binary = atob(base64Wav)
    const bytes = new Uint8Array(binary.length)
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)

    setTtsPlaying(true)
    ctx.decodeAudioData(bytes.buffer).then(audioBuffer => {
      const source = ctx.createBufferSource()
      source.buffer = audioBuffer
      source.connect(ctx.destination)
      source.onended = () => {
        ttsScheduledRef.current = ttsScheduledRef.current.filter(s => s !== source)
        if (ttsScheduledRef.current.length === 0) {
          setTimeout(() => setTtsPlaying(false), 300)
        }
      }
      ttsScheduledRef.current.push(source)
      source.start()
    }).catch(err => {
      console.error('[tts] Failed to decode backend audio:', err)
      setTtsPlaying(false)
    })
  }

  function speakText(text) {
    if (TTS_MODE === 'backend') return
    if (!ttsWorkerRef.current || !ttsReady || !text) return
    stopTts()
    const ctx = ensureTtsCtx()
    ttsNextTimeRef.current = ctx.currentTime
    ttsDoneRef.current = false
    setTtsPlaying(true)
    ttsWorkerRef.current.postMessage({ type: 'synthesize', text: stripMarkdown(text) })
  }

  function stopTts() {
    if (TTS_MODE === 'frontend') {
      ttsWorkerRef.current?.postMessage({ type: 'stop' })
    }
    clearTimeout(ttsEndTimerRef.current)
    ttsEndTimerRef.current = null
    for (const src of ttsScheduledRef.current) {
      try { src.stop() } catch (_) {}
    }
    ttsScheduledRef.current = []
    ttsQueueRef.current = []
    ttsNextTimeRef.current = 0
    ttsDoneRef.current = false
    setTtsPlaying(false)
  }

  useEffect(()=>{
    try{
      const raw = localStorage.getItem('agentsim_conversations')
      if(raw){
        const parsed = JSON.parse(raw)
        setConversations(parsed)
        if(parsed.length>0){
          setActiveConv(parsed[0].id)
          setChat(parsed[0].messages || [])
        }
      }else{
        const id = Date.now()
        const conv = {id, title:'New chat', messages:[]}
        setConversations([conv])
        setActiveConv(id)
        setChat([])
      }
    }catch(e){
      console.error('Failed to load conversations', e)
    }
    if(chatRef.current) chatRef.current.scrollTop = chatRef.current.scrollHeight
  },[])

  useEffect(()=>{
    if(chatRef.current) chatRef.current.scrollTop = chatRef.current.scrollHeight
  },[chat])

  function applyStartMetadata(data) {
    setConnected(true)
    setSessions(data.session_ids || {})
    setScenarioLabel(data.scenario_label || 'scenario template')
  }

  function applyStartupGreeting(data) {
    if (!data.greeting) return
    if (ttsEnabledRef.current) {
      if (TTS_MODE === 'backend' && data.audio) {
        playBackendAudio(data.audio, data.sample_rate)
      } else {
        speakText(data.greeting)
      }
    }
    const greetingMsg = {sender:'agent', text: data.greeting, timestamp: new Date().toISOString()}
    setChat([greetingMsg])
    const convId = activeConvRef.current
    if (convId) {
      setConversations(prev => {
        const next = prev.map(c => c.id === convId ? {...c, messages: [greetingMsg]} : c)
        saveConversations(next)
        return next
      })
    }
  }

  async function pollStartStatus() {
    const deadline = Date.now() + 120000
    while (Date.now() < deadline) {
      await new Promise(resolve => setTimeout(resolve, 400))
      const res = await fetch('/api/start/status')
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Failed to poll startup status')
      }
      if (data.startup_state === 'ready') return data
      if (data.startup_state === 'error') {
        throw new Error(data.startup_error || 'Startup failed')
      }
    }
    throw new Error('Timed out waiting for the local model to finish startup')
  }

  async function start(){
    setConnecting(true)
    ensureTtsCtx()
    try {
      const res = await fetch('/api/start', {method:'POST'})
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Failed to start session')
      }
      applyStartMetadata(data)
      if (data.greeting) {
        applyStartupGreeting(data)
      } else {
        const readyData = await pollStartStatus()
        applyStartMetadata(readyData)
        applyStartupGreeting(readyData)
      }
    } catch(e) {
      console.error('Failed to start session', e)
    } finally {
      setConnecting(false)
    }
  }

  function saveConversations(list){
    try{
      localStorage.setItem('agentsim_conversations', JSON.stringify(list))
    }catch(e){
      console.error(e)
    }
  }

  function confirmDelete(id) {
    const conv = conversations.find(c => c.id === id)
    setDeleteTarget({ id, title: conv?.title || 'this chat' })
  }

  function buildMessageId() {
    return `${Date.now()}-${Math.random().toString(16).slice(2)}`
  }

  const commitDelete = useCallback(() => {
    const id = deleteTarget?.id
    setDeleteTarget(null)
    if (!id) return
    const next = conversations.filter(c => c.id !== id)
    saveConversations(next)
    setConversations(next)
    if (activeConv === id) {
      const fallback = next[0]
      setActiveConv(fallback?.id ?? null)
      setChat(fallback?.messages ?? [])
    }
  }, [deleteTarget, conversations, activeConv])

  const cancelDelete = useCallback(() => setDeleteTarget(null), [])

  function pushMessageToConversation(convId, message, persist = true){
    setConversations(prev=>{
      const next = prev.map(c=> c.id===convId ? {...c, messages:[...(c.messages||[]), message], title: c.title || 'Chat'} : c)
      if (persist) saveConversations(next)
      return next
    })
    if(activeConvRef.current === convId){
      setChat(prev=>[...prev, message])
    }
  }

  function updateConversationMessage(convId, messageId, updater, persist = true) {
    const applyUpdate = (message) => message.id === messageId ? updater(message) : message
    setConversations(prev => {
      const next = prev.map(c => c.id === convId ? {...c, messages: (c.messages || []).map(applyUpdate)} : c)
      if (persist) saveConversations(next)
      return next
    })
    if (activeConvRef.current === convId) {
      setChat(prev => prev.map(applyUpdate))
    }
  }

  function parseSseBlock(block) {
    const lines = block.replace(/\r/g, '').split('\n')
    let event = 'message'
    const dataLines = []
    for (const line of lines) {
      if (line.startsWith('event:')) {
        event = line.slice(6).trim()
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart())
      }
    }
    if (dataLines.length === 0) return null
    try {
      return { event, payload: JSON.parse(dataLines.join('\n')) }
    } catch (error) {
      console.error('Failed to parse stream event', error, block)
      return null
    }
  }

  async function sendMessage(text){
    if(!connected || connecting || !text || isSendingRef.current) return
    isSendingRef.current = true
    setIsSending(true)
    const userMsg = {id: buildMessageId(), sender:'user', text, timestamp: new Date().toISOString()}
    let convId = activeConvRef.current
    if(!convId){
      const id = Date.now()
      const conv = {id, title:'New chat', messages:[]}
      setConversations([conv])
      setActiveConv(id)
      convId = id
    }
    setChat(prev => [...prev, userMsg])
    setConversations(prev => {
      const next = prev.map(c => c.id === convId ? {...c, messages:[...(c.messages||[]), userMsg], title: c.title || 'Chat'} : c)
      saveConversations(next)
      return next
    })

    const agentMessageId = buildMessageId()

    try{
      pushMessageToConversation(convId, {
        id: agentMessageId,
        sender:'agent',
        text: '',
        timestamp: new Date().toISOString(),
        model: 'scenario-agent',
        streaming: true,
      }, false)

      const res = await fetch('/api/send/stream', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({message: text})
      })
      if (!res.ok) {
        let detail = `HTTP ${res.status}`
        try {
          const data = await res.json()
          detail = data.detail || detail
        } catch (_) {}
        throw new Error(detail)
      }

      if (!res.body) {
        throw new Error('Streaming response body unavailable')
      }

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let agentText = ''
      let finalPayload = null

      const applyAgentText = (nextText, extras = {}, persist = false) => {
        updateConversationMessage(
          convId,
          agentMessageId,
          current => ({
            ...current,
            text: nextText,
            ...extras,
          }),
          persist,
        )
      }

      while (true) {
        const { value, done } = await reader.read()
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done })

        let boundary = buffer.indexOf('\n\n')
        while (boundary !== -1) {
          const rawBlock = buffer.slice(0, boundary)
          buffer = buffer.slice(boundary + 2)
          boundary = buffer.indexOf('\n\n')

          const parsed = parseSseBlock(rawBlock)
          if (!parsed) continue

          if (parsed.event === 'delta') {
            agentText += parsed.payload.text || ''
            applyAgentText(agentText, {
              model: parsed.payload.model_name || 'scenario-agent',
              streaming: true,
            })
            continue
          }

          if (parsed.event === 'done') {
            finalPayload = parsed.payload
            agentText = parsed.payload.output || agentText
            applyAgentText(agentText, {
              model: parsed.payload.model_name || parsed.payload.routed_server || 'scenario-agent',
              streaming: false,
            }, true)
            continue
          }

          if (parsed.event === 'error') {
            const errorText = parsed.payload.error || 'Streaming failed'
            const interruptedText = agentText
              ? `${agentText}\n\n[stream interrupted: ${errorText}]`
              : `Error: ${errorText}`
            applyAgentText(interruptedText, {
              model: 'error',
              streaming: false,
            }, true)
            throw new Error(errorText)
          }
        }

        if (done) break
      }

      if (buffer.trim()) {
        const parsed = parseSseBlock(buffer.trim())
        if (parsed?.event === 'done') {
          finalPayload = parsed.payload
          agentText = parsed.payload.output || agentText
          applyAgentText(agentText, {
            model: parsed.payload.model_name || parsed.payload.routed_server || 'scenario-agent',
            streaming: false,
          }, true)
        }
      }

      if (!finalPayload) {
        throw new Error('Streaming ended before a final response arrived')
      }

      if (finalPayload && ttsEnabledRef.current && agentText) {
        if (TTS_MODE === 'backend' && finalPayload.audio) {
          playBackendAudio(finalPayload.audio, finalPayload.sample_rate)
        } else {
          speakText(agentText)
        }
      }
    }catch(e){
      updateConversationMessage(convId, agentMessageId, current => ({
        ...current,
        text: current.text
          ? current.text
          : ('Error: ' + String(e)),
        model: 'error',
        streaming: false,
      }), true)
    }finally{
      setInput('')
      setIsSending(false)
      isSendingRef.current = false
    }
  }

  function handleKeyDown(e){
    if(e.key === 'Enter' && !e.shiftKey){
      e.preventDefault()
      if(input.trim() && !isSending) sendMessage(input.trim())
    }
  }

  async function end(){
    stopTts()
    ttsCtxRef.current?.close().catch(() => {})
    ttsCtxRef.current = null
    await fetch('/api/end', {method:'POST'})
    setConnected(false)
    setSessions({})
    setChat([])
  }

  const sessionLabel = connecting
    ? 'Connecting to local model…'
    : connected
      ? 'Local model ready'
      : 'Not connected'

  const speechLabel = {
    idle: null,
    loading: 'Loading speech model…',
    ready: null,
    listening: null,
    transcribing: 'Transcribing…',
    error: 'Speech unavailable',
  }[speechStatus]

  return (
    <div className="app">
      {deleteTarget && (
        <ConfirmModal
          message={`Delete "${deleteTarget.title}"? This cannot be undone.`}
          onConfirm={commitDelete}
          onCancel={cancelDelete}
        />
      )}
      <aside className="sidebar" aria-label="Conversations">
        <div className="sidebar-top">
          <div className="brand-mark" aria-hidden>&#9670;</div>
          <span className="brand-name">AgentSim</span>
        </div>
        <button
          type="button"
          className="btn-new-chat"
          onClick={()=>{ const id = Date.now(); setConversations([{id,title:'New chat'}, ...conversations]); setActiveConv(id); setChat([])}}
        >
          <IconNewChat />
          New chat
        </button>
        <ul className="conversations">
          {conversations.map(c => (
            <li key={c.id} className={`conv-li ${c.id===activeConv? 'active':''}`}>
              <button
                type="button"
                className={`conv ${c.id===activeConv? 'active':''}`}
                onClick={()=>{ setActiveConv(c.id); setChat(c.messages||[]) }}
              >
                <span className="conv-title">{c.title}</span>
                <span className="conv-meta">{(c.messages||[]).length} messages</span>
              </button>
              <button
                type="button"
                className="conv-delete"
                onClick={e=>{ e.stopPropagation(); confirmDelete(c.id) }}
                aria-label="Delete conversation"
                title="Delete"
              >
                <IconTrash />
              </button>
            </li>
          ))}
        </ul>
        <div className="sidebar-footer">
          {!connected ? (
            <button type="button" className="btn-sidebar btn-primary" onClick={start} disabled={connecting}>
              {connecting ? 'Connecting…' : 'Start session'}
            </button>
          ) : (
            <button type="button" className="btn-sidebar btn-ghost" onClick={end}>End session</button>
          )}
        </div>
      </aside>

      <div className="workspace">
        <header className="topbar">
          <div className="topbar-title">
            <h1>AgentSim</h1>
            <span className="topbar-sub">{scenarioLabel} &middot; local model</span>
          </div>
          <div className={`session-pill ${connected ? 'on' : ''} ${connecting ? 'connecting' : ''}`} title={sessionLabel}>
            <span className="session-dot" aria-hidden />
            {sessionLabel}
          </div>
        </header>

        <main className="main">
          <div className="chat-scroll" ref={chatRef}>
            <div className="chat-inner">
              {chat.length === 0 && !isSending && (
                <div className="empty-state">
                  <h2>{connecting ? 'Preparing your scenario…' : 'How can I help you today?'}</h2>
                  <p>
                    {connecting
                      ? 'Warming the local model and generating the opening turn.'
                      : 'Start a session from the sidebar, then speak or type a message.'}
                  </p>
                </div>
              )}
              {chat.map((c, i)=> (
                <div key={i} className={`turn ${c.sender==='agent'? 'assistant' : 'user'}`}>
                  {c.sender==='agent' ? (
                    <>
                      <div className="avatar assistant-avatar" aria-hidden>AS</div>
                      <div className="turn-body">
                        <div className="prose assistant-prose"><Markdown>{c.text}</Markdown></div>
                        {c.model && c.model !== 'scenario-agent' && (
                          <span className="model-chip">{c.model}</span>
                        )}
                      </div>
                    </>
                  ) : (
                    <div className="turn-body user-turn">
                      <div className="user-bubble">{c.text}</div>
                    </div>
                  )}
                </div>
              ))}
              {isSending && (
                <div className="turn assistant">
                  <div className="avatar assistant-avatar" aria-hidden>AS</div>
                  <div className="turn-body">
                    <div className="typing" aria-label="Assistant is typing">
                      <span className="dot" /><span className="dot" /><span className="dot" />
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="composer-zone">
            <div className="composer-shell">
              <button
                type="button"
                className={`composer-mic ${speechStatus === 'listening' ? 'mic-on' : ''} ${speechStatus === 'transcribing' ? 'mic-busy' : ''}`}
                onClick={() => setSpeechEnabled(s => !s)}
                disabled={speechStatus === 'loading' || speechStatus === 'idle'}
                title={speechEnabled ? 'Disable voice input' : 'Enable voice input'}
                aria-label={speechEnabled ? 'Disable voice input' : 'Enable voice input'}
              >
                {speechEnabled && speechStatus !== 'error' ? <IconMic /> : <IconMicOff />}
              </button>
              <button
                type="button"
                className={`composer-mic ${ttsEnabled ? 'mic-on' : ''}`}
                onClick={() => { setTtsEnabled(s => { if (s) stopTts(); return !s }); }}
                title={ttsEnabled ? 'Disable voice output' : 'Enable voice output'}
                aria-label={ttsEnabled ? 'Disable voice output' : 'Enable voice output'}
              >
                {ttsEnabled ? <IconSpeaker /> : <IconSpeakerOff />}
              </button>
              <textarea
                className="composer-input"
                value={input}
                onChange={e=>setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Message AgentSim…"
                rows={1}
                disabled={!connected || connecting || isSending}
              />
              <button
                type="button"
                className="composer-send"
                onClick={()=>sendMessage(input.trim())}
                disabled={!connected || connecting || isSending || !input.trim()}
                aria-label="Send message"
              >
                <IconSend />
              </button>
            </div>
            {speechLabel && (
              <div className="speech-status" role="status">
                <span className="speech-status-dot" aria-hidden />
                {speechLabel}
              </div>
            )}
            <p className="composer-footnote">Local scenario simulation &middot; experimental</p>
          </div>
        </main>
      </div>
    </div>
  )
}

export default App

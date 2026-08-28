import React, { useState, useRef, useEffect } from 'react';
import { Play, RefreshCw, Copy, Check, Sliders, Zap, Sparkles } from 'lucide-react';
import { InfernaApiService } from '../../services/api';

const PROMPT_TEMPLATES = [
  { label: 'Continuous Batching', prompt: 'Explain how continuous batching in LLM inference servers avoids fixed batch-completion barriers compared to static batching.' },
  { label: 'Paged KV Cache', prompt: 'What is the role of physical block tables in paged KV cache allocation and how does it reduce memory fragmentation?' },
  { label: 'Python Async Loop', prompt: 'Write a Python function that uses asyncio queues to process incoming token events from a worker loop.' },
];

export const PlaygroundView: React.FC = () => {
  const [prompt, setPrompt] = useState(PROMPT_TEMPLATES[0].prompt);
  const [maxTokens, setMaxTokens] = useState(128);
  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(0.9);
  
  const [isGenerating, setIsGenerating] = useState(false);
  const [streamedText, setStreamedText] = useState('');
  const [tokenCount, setTokenCount] = useState(0);
  const [ttftMs, setTtftMs] = useState<number | null>(null);
  const [tpotMs, setTpotMs] = useState<number | null>(null);
  const [totalLatencyMs, setTotalLatencyMs] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const startTimeRef = useRef<number>(0);
  const firstTokenTimeRef = useRef<number | null>(null);
  const tokenStreamRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (tokenStreamRef.current) {
      tokenStreamRef.current.scrollTop = tokenStreamRef.current.scrollHeight;
    }
  }, [streamedText]);

  const handleGenerate = async () => {
    if (!prompt.trim() || isGenerating) return;

    setIsGenerating(true);
    setStreamedText('');
    setTokenCount(0);
    setTtftMs(null);
    setTpotMs(null);
    setTotalLatencyMs(null);
    setErrorMsg(null);

    startTimeRef.current = performance.now();
    firstTokenTimeRef.current = null;

    let localTokens = 0;

    await InfernaApiService.streamGenerate(
      {
        prompt,
        max_tokens: maxTokens,
        temperature,
        top_p: topP,
      },
      (tokenText) => {
        const now = performance.now();
        if (firstTokenTimeRef.current === null) {
          firstTokenTimeRef.current = now;
          setTtftMs(now - startTimeRef.current);
        }
        localTokens++;
        setTokenCount(localTokens);
        setStreamedText((prev) => prev + tokenText);
      },
      () => {
        const endTime = performance.now();
        const total = endTime - startTimeRef.current;
        setTotalLatencyMs(total);
        if (firstTokenTimeRef.current !== null && localTokens > 1) {
          const decodeDuration = endTime - firstTokenTimeRef.current;
          setTpotMs(decodeDuration / (localTokens - 1));
        }
        setIsGenerating(false);
      },
      (err) => {
        setErrorMsg(err);
        setIsGenerating(false);
      }
    );
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(streamedText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 320px', gap: '24px' }}>
      {/* Left Panel: Prompt & Generation Output */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        {/* Templates */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '4px' }}>
            <Sparkles size={14} color="#00f2fe" /> Presets:
          </span>
          {PROMPT_TEMPLATES.map((tmpl, idx) => (
            <button
              key={idx}
              className="btn btn-secondary"
              style={{ padding: '4px 10px', fontSize: '0.75rem', borderRadius: '6px' }}
              onClick={() => setPrompt(tmpl.prompt)}
            >
              {tmpl.label}
            </button>
          ))}
        </div>

        {/* Input Prompt Box */}
        <div className="glass-card" style={{ padding: '16px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
          <label style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--text-muted)' }}>
            Prompt Text
          </label>
          <textarea
            className="textarea-field"
            rows={4}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Type your prompt here..."
          />
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
              Est. prompt tokens: ~{Math.ceil(prompt.length / 4)}
            </span>
            <button
              className="btn btn-primary"
              onClick={handleGenerate}
              disabled={isGenerating || !prompt.trim()}
            >
              {isGenerating ? (
                <>
                  <RefreshCw size={16} className="spin" style={{ animation: 'spin 1s linear infinite' }} /> Generating...
                </>
              ) : (
                <>
                  <Play size={16} /> Submit Stream
                </>
              )}
            </button>
          </div>
        </div>

        {/* Streamed Output Box */}
        <div className="glass-card" style={{ padding: '16px', flex: 1, display: 'flex', flexDirection: 'column', gap: '12px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Zap size={16} color="#38bdf8" />
              <span style={{ fontSize: '0.85rem', fontWeight: 600, color: '#fff' }}>Streamed Token Output</span>
            </div>
            {streamedText && (
              <button className="btn btn-secondary" style={{ padding: '4px 10px', fontSize: '0.75rem' }} onClick={handleCopy}>
                {copied ? <Check size={14} color="#34d399" /> : <Copy size={14} />} {copied ? 'Copied' : 'Copy'}
              </button>
            )}
          </div>

          {errorMsg && (
            <div className="badge badge-danger" style={{ width: '100%', padding: '10px', borderRadius: '6px' }}>
              Error: {errorMsg}
            </div>
          )}

          <div ref={tokenStreamRef} className="token-stream-box">
            {streamedText ? (
              <span>{streamedText}<span style={{ display: isGenerating ? 'inline-block' : 'none', width: '8px', height: '14px', background: '#00f2fe', marginLeft: '4px', verticalAlign: 'middle', animation: 'pulse-ring 1s infinite' }} /></span>
            ) : (
              <span style={{ color: 'var(--text-dim)', fontStyle: 'italic' }}>
                {isGenerating ? 'Waiting for first token...' : 'Click "Submit Stream" to generate tokens.'}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Right Sidebar: Generation Parameters & Telemetry */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        {/* Parameters */}
        <div className="glass-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '16px' }}>
            <Sliders size={18} color="#38bdf8" />
            <h3 style={{ fontSize: '1rem', color: '#fff' }}>Parameters</h3>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '6px' }}>
                <span>Max Tokens</span>
                <span style={{ color: '#38bdf8', fontWeight: 600 }}>{maxTokens}</span>
              </div>
              <input
                type="range"
                min="16"
                max="512"
                step="16"
                value={maxTokens}
                onChange={(e) => setMaxTokens(parseInt(e.target.value))}
                style={{ width: '100%' }}
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '6px' }}>
                <span>Temperature</span>
                <span style={{ color: '#38bdf8', fontWeight: 600 }}>{temperature}</span>
              </div>
              <input
                type="range"
                min="0.0"
                max="1.5"
                step="0.05"
                value={temperature}
                onChange={(e) => setTemperature(parseFloat(e.target.value))}
                style={{ width: '100%' }}
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '6px' }}>
                <span>Top-P (Nucleus)</span>
                <span style={{ color: '#38bdf8', fontWeight: 600 }}>{topP}</span>
              </div>
              <input
                type="range"
                min="0.1"
                max="1.0"
                step="0.05"
                value={topP}
                onChange={(e) => setTopP(parseFloat(e.target.value))}
                style={{ width: '100%' }}
              />
            </div>
          </div>
        </div>

        {/* Real-time Telemetry Stats */}
        <div className="glass-card" style={{ padding: '20px' }}>
          <h3 style={{ fontSize: '1rem', color: '#fff', marginBottom: '16px' }}>Request Telemetry</h3>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
              <span style={{ color: 'var(--text-muted)' }}>Generated Tokens:</span>
              <span style={{ color: '#fff', fontWeight: 700 }}>{tokenCount}</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
              <span style={{ color: 'var(--text-muted)' }}>TTFT (Time-to-First-Token):</span>
              <span style={{ color: '#00f2fe', fontWeight: 700 }}>
                {ttftMs !== null ? `${ttftMs.toFixed(1)} ms` : '--'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
              <span style={{ color: 'var(--text-muted)' }}>TPOT (Time-per-Token):</span>
              <span style={{ color: '#34d399', fontWeight: 700 }}>
                {tpotMs !== null ? `${tpotMs.toFixed(1)} ms/tok` : '--'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
              <span style={{ color: 'var(--text-muted)' }}>Total Latency:</span>
              <span style={{ color: '#fff', fontWeight: 700 }}>
                {totalLatencyMs !== null ? `${(totalLatencyMs / 1000).toFixed(2)} s` : '--'}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

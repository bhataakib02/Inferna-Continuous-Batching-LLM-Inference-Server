import React, { useState, useEffect } from 'react';
import { Layers, Activity, Plus } from 'lucide-react';

interface SimulatedSequence {
  id: string;
  state: 'prefill' | 'decode' | 'finished';
  promptLen: number;
  generatedCount: number;
  maxTokens: number;
  color: string;
}

const COLORS = ['#38bdf8', '#c084fc', '#34d399', '#fbbf24', '#f43f5e', '#a855f7', '#06b6d4'];

export const BatchingView: React.FC = () => {
  const [stepCount, setStepCount] = useState<number>(42);
  const [sequences, setSequences] = useState<SimulatedSequence[]>([
    { id: 'req-101', state: 'decode', promptLen: 64, generatedCount: 45, maxTokens: 128, color: COLORS[0] },
    { id: 'req-102', state: 'decode', promptLen: 32, generatedCount: 12, maxTokens: 64, color: COLORS[1] },
    { id: 'req-103', state: 'prefill', promptLen: 128, generatedCount: 0, maxTokens: 100, color: COLORS[2] },
  ]);
  const [isAutoStepping, setIsAutoStepping] = useState(true);

  // Auto-stepping continuous batch simulator
  useEffect(() => {
    if (!isAutoStepping) return;
    const interval = setInterval(() => {
      handleStep();
    }, 1200);
    return () => clearInterval(interval);
  }, [isAutoStepping, sequences]);

  const handleStep = () => {
    setStepCount((prev) => prev + 1);

    setSequences((prev) => {
      let updated = prev.map((seq) => {
        if (seq.state === 'prefill') {
          return { ...seq, state: 'decode' as const, generatedCount: 1 };
        } else if (seq.state === 'decode') {
          const nextCount = seq.generatedCount + 1;
          if (nextCount >= seq.maxTokens) {
            return { ...seq, state: 'finished' as const, generatedCount: nextCount };
          }
          return { ...seq, generatedCount: nextCount };
        }
        return seq;
      }).filter((s) => s.state !== 'finished');

      // Randomly inject new request if batch has space
      if (updated.length < 5 && Math.random() > 0.4) {
        const newId = `req-${Math.floor(100 + Math.random() * 900)}`;
        const newSeq: SimulatedSequence = {
          id: newId,
          state: 'prefill',
          promptLen: Math.floor(16 + Math.random() * 96),
          generatedCount: 0,
          maxTokens: Math.floor(32 + Math.random() * 96),
          color: COLORS[Math.floor(Math.random() * COLORS.length)],
        };
        updated.push(newSeq);
      }
      return updated;
    });
  };

  const handleAddRequest = () => {
    const newId = `req-user-${Math.floor(100 + Math.random() * 800)}`;
    const newSeq: SimulatedSequence = {
      id: newId,
      state: 'prefill',
      promptLen: 48,
      generatedCount: 0,
      maxTokens: 64,
      color: COLORS[Math.floor(Math.random() * COLORS.length)],
    };
    setSequences((prev) => [...prev, newSeq]);
  };

  const prefillCount = sequences.filter((s) => s.state === 'prefill').length;
  const decodeCount = sequences.filter((s) => s.state === 'decode').length;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Header Info */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <h2 style={{ fontSize: '1.3rem', color: '#fff', marginBottom: '4px', display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Layers color="#38bdf8" /> Continuous Batching Execution Loop
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              Every step executes <strong>ONE</strong> batched forward pass over active sequences. Prefill and decode steps run dynamically as requests enter or complete.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '12px' }}>
            <button className="btn btn-secondary" onClick={handleAddRequest}>
              <Plus size={16} /> Inject Request
            </button>
            <button className="btn btn-primary" onClick={() => setIsAutoStepping(!isAutoStepping)}>
              {isAutoStepping ? 'Pause Step Loop' : 'Resume Loop'}
            </button>
          </div>
        </div>
      </div>

      {/* Step Banner Metrics */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '16px' }}>
        <div className="glass-card" style={{ padding: '16px' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Worker Step #</span>
          <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#fff', fontFamily: 'var(--font-code)' }}>{stepCount}</div>
        </div>

        <div className="glass-card" style={{ padding: '16px', borderLeft: '3px solid #ec4899' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Prefilling Sequences</span>
          <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#ec4899', fontFamily: 'var(--font-heading)' }}>{prefillCount}</div>
        </div>

        <div className="glass-card" style={{ padding: '16px', borderLeft: '3px solid #38bdf8' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Decoding Sequences</span>
          <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#38bdf8', fontFamily: 'var(--font-heading)' }}>{decodeCount}</div>
        </div>

        <div className="glass-card" style={{ padding: '16px', borderLeft: '3px solid #34d399' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Total Active Batch</span>
          <div style={{ fontSize: '1.6rem', fontWeight: 800, color: '#34d399', fontFamily: 'var(--font-heading)' }}>{sequences.length}</div>
        </div>
      </div>

      {/* Live Iteration Visualizer Grid */}
      <div className="glass-card" style={{ padding: '24px' }}>
        <h3 style={{ fontSize: '1.1rem', color: '#fff', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Activity size={18} color="#00f2fe" /> Active Batch Membership (Iteration View)
        </h3>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {sequences.map((seq) => {
            const progress = (seq.generatedCount / seq.maxTokens) * 100;
            return (
              <div
                key={seq.id}
                style={{
                  background: 'rgba(3, 7, 18, 0.6)',
                  padding: '16px',
                  borderRadius: '10px',
                  border: `1px solid ${seq.color}40`,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '10px',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                    <span style={{ fontFamily: 'var(--font-code)', fontSize: '0.9rem', color: seq.color, fontWeight: 700 }}>
                      {seq.id}
                    </span>
                    <span className={`badge ${seq.state === 'prefill' ? 'badge-danger' : 'badge-info'}`}>
                      {seq.state === 'prefill' ? 'PREFILLING (Prompt)' : 'DECODING (1 tok/step)'}
                    </span>
                  </div>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontFamily: 'var(--font-code)' }}>
                    {seq.generatedCount} / {seq.maxTokens} tokens generated
                  </span>
                </div>

                {/* Progress bar */}
                <div style={{ height: '8px', background: 'rgba(255,255,255,0.08)', borderRadius: '4px', overflow: 'hidden' }}>
                  <div
                    style={{
                      width: `${Math.min(100, Math.max(5, progress))}%`,
                      height: '100%',
                      background: seq.state === 'prefill' ? 'linear-gradient(90deg, #ec4899, #8b5cf6)' : `linear-gradient(90deg, ${seq.color}, #00f2fe)`,
                      transition: 'width 0.3s ease',
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

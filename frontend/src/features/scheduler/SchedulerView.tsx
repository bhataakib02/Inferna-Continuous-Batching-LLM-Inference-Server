import React, { useState } from 'react';
import { Cpu } from 'lucide-react';

export const SchedulerView: React.FC = () => {
  const [selectedPolicy, setSelectedPolicy] = useState<'fifo' | 'sjf' | 'fairness'>('fifo');

  const policies = [
    {
      id: 'fifo' as const,
      name: 'FIFO (First-In-First-Out)',
      type: 'Baseline Policy',
      description: 'Admits requests strictly in arrival order until page capacity is exhausted. Honest baseline for benchmark comparison.',
      pros: 'Guaranteed fairness, no request starvation, deterministic behavior.',
      cons: 'A long prompt can block smaller requests behind it.',
    },
    {
      id: 'sjf' as const,
      name: 'SJF (Shortest Job First)',
      type: 'Phase 9 Research Experiment',
      description: 'Sorts pending requests by estimated token length and admits smaller requests first to maximize completion rate.',
      pros: 'Dramatically reduces average queue wait time and p50 TTFT.',
      cons: 'Risk of starving long requests under heavy continuous load.',
    },
    {
      id: 'fairness' as const,
      name: 'Fairness-Aware (Starvation Bounded)',
      type: 'Hybrid Production Policy',
      description: 'Combines SJF throughput gains with a maximum wait step threshold to promote aging long requests.',
      pros: 'Balances low p50 latency with strict p99 tail-wait bounds.',
      cons: 'Requires tuning max_wait_steps threshold parameter.',
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Banner */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <h2 style={{ fontSize: '1.3rem', color: '#fff', marginBottom: '4px', display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Cpu color="#fbbf24" /> Scheduler & Admission Control Subsystem
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              Coordinates pending request admission, page capacity checks via <code>KVCacheManager</code>, and batch membership lifecycle.
            </p>
          </div>
          <div className="badge badge-success">
            Single Admission Authority
          </div>
        </div>
      </div>

      {/* Policy Selector Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '16px' }}>
        {policies.map((p) => {
          const isSelected = selectedPolicy === p.id;
          return (
            <div
              key={p.id}
              className={`glass-card ${isSelected ? 'glass-card-interactive' : ''}`}
              onClick={() => setSelectedPolicy(p.id)}
              style={{
                padding: '20px',
                border: isSelected ? '1px solid #38bdf8' : '1px solid var(--border-subtle)',
                background: isSelected ? 'rgba(56, 189, 248, 0.08)' : 'var(--bg-card)',
                cursor: 'pointer',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
                <span className="badge badge-info" style={{ fontSize: '0.65rem' }}>{p.type}</span>
                {isSelected && <span style={{ color: '#38bdf8', fontSize: '0.75rem', fontWeight: 700 }}>ACTIVE</span>}
              </div>
              <h3 style={{ fontSize: '1.1rem', color: '#fff', marginBottom: '8px' }}>{p.name}</h3>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '14px', lineHeight: 1.5 }}>
                {p.description}
              </p>
              <div style={{ fontSize: '0.75rem', color: '#34d399', marginBottom: '4px' }}>
                ✓ {p.pros}
              </div>
              <div style={{ fontSize: '0.75rem', color: '#fb7185' }}>
                ⚠ {p.cons}
              </div>
            </div>
          );
        })}
      </div>

      {/* Selected Policy Detail Banner */}
      <div className="glass-card" style={{ padding: '24px' }}>
        <h3 style={{ fontSize: '1.1rem', color: '#fff', marginBottom: '12px' }}>
          Current Active Policy: <span style={{ color: '#38bdf8' }}>{selectedPolicy.toUpperCase()}</span>
        </h3>
        <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
          To change the server policy dynamically, set <code>SCHEDULING_POLICY={selectedPolicy}</code> in <code>.env</code> and restart the server.
        </p>
      </div>
    </div>
  );
};

import React, { useState } from 'react';
import { Database } from 'lucide-react';
import { MetricsSummary } from '../../types';

interface KVCacheViewProps {
  metrics: MetricsSummary;
}

export const KVCacheView: React.FC<KVCacheViewProps> = ({ metrics }) => {
  const [selectedBlock, setSelectedBlock] = useState<number | null>(null);

  // Generate 256 physical blocks for visual grid representation
  const totalGridBlocks = 256;
  const allocatedBlocksCount = Math.floor(metrics.kv_utilization * totalGridBlocks);

  const mockSequenceTables = [
    { seqId: 'seq-req-101', blocks: [12, 13, 14, 45, 46], tokens: 74, color: '#38bdf8' },
    { seqId: 'seq-req-102', blocks: [88, 89], tokens: 28, color: '#c084fc' },
    { seqId: 'seq-req-103', blocks: [201, 202, 203, 204], tokens: 60, color: '#34d399' },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Banner */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <h2 style={{ fontSize: '1.3rem', color: '#fff', marginBottom: '4px', display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Database color="#c084fc" /> Physical Paged KV Cache Memory Layout
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              Maps logical sequence tokens into pre-allocated physical K/V blocks. Eliminates virtual memory fragmentation and permits O(1) page allocation and reuse.
            </p>
          </div>
          <div className="badge badge-info" style={{ padding: '6px 12px' }}>
            Contiguous-Gather HF Attention Bridge
          </div>
        </div>
      </div>

      {/* Metric Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '16px' }}>
        <div className="glass-card" style={{ padding: '16px' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Total Pool Capacity</span>
          <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#fff' }}>1,024 blocks</div>
          <span style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>16 tokens / block = 16,384 tokens</span>
        </div>

        <div className="glass-card" style={{ padding: '16px', borderLeft: '3px solid #0284c7' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Allocated Blocks</span>
          <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#38bdf8' }}>{metrics.kv_pages_allocated}</div>
        </div>

        <div className="glass-card" style={{ padding: '16px', borderLeft: '3px solid #10b981' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Free Pool Blocks</span>
          <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#34d399' }}>{metrics.kv_pages_free}</div>
        </div>

        <div className="glass-card" style={{ padding: '16px', borderLeft: '3px solid #c084fc' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Utilization Ratio</span>
          <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#c084fc' }}>{(metrics.kv_utilization * 100).toFixed(1)}%</div>
        </div>
      </div>

      {/* Main Grid View & Table */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 340px', gap: '24px' }}>
        {/* Memory Map Visualizer */}
        <div className="glass-card" style={{ padding: '24px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
            <h3 style={{ fontSize: '1rem', color: '#fff' }}>Physical Block Array (256 Sample Display)</h3>
            <div style={{ display: 'flex', gap: '16px', fontSize: '0.75rem' }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: '6px', color: 'var(--text-muted)' }}>
                <span style={{ width: '10px', height: '10px', background: '#0284c7', borderRadius: '2px' }} /> Allocated
              </span>
              <span style={{ display: 'flex', alignItems: 'center', gap: '6px', color: 'var(--text-muted)' }}>
                <span style={{ width: '10px', height: '10px', background: 'rgba(30, 41, 59, 0.8)', borderRadius: '2px', border: '1px solid rgba(255,255,255,0.1)' }} /> Free
              </span>
            </div>
          </div>

          <div className="kv-grid">
            {Array.from({ length: totalGridBlocks }).map((_, idx) => {
              const isAllocated = idx < allocatedBlocksCount;
              return (
                <div
                  key={idx}
                  className={`kv-block ${isAllocated ? 'allocated' : 'free'}`}
                  onClick={() => setSelectedBlock(idx)}
                  title={`Block #${idx} (${isAllocated ? 'Allocated' : 'Free'})`}
                />
              );
            })}
          </div>

          {selectedBlock !== null && (
            <div style={{ marginTop: '16px', padding: '12px', background: 'rgba(15, 23, 42, 0.9)', borderRadius: '8px', border: '1px solid var(--border-subtle)', fontSize: '0.85rem' }}>
              <strong>Block #{selectedBlock} Details:</strong> Capacity = 16 tokens | Shape = (16, num_heads, head_dim) | Dtype = float16
            </div>
          )}
        </div>

        {/* Per-sequence Block Tables */}
        <div className="glass-card" style={{ padding: '24px' }}>
          <h3 style={{ fontSize: '1rem', color: '#fff', marginBottom: '16px' }}>Per-Sequence Block Tables</h3>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
            {mockSequenceTables.map((seq) => (
              <div key={seq.seqId} style={{ background: 'rgba(3, 7, 18, 0.5)', padding: '12px', borderRadius: '8px', border: `1px solid ${seq.color}40` }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
                  <span style={{ color: seq.color, fontFamily: 'var(--font-code)', fontSize: '0.85rem', fontWeight: 600 }}>{seq.seqId}</span>
                  <span style={{ color: 'var(--text-dim)', fontSize: '0.75rem' }}>{seq.tokens} tokens</span>
                </div>
                <div style={{ display: 'flex', gap: '4px', flexWrap: 'wrap' }}>
                  {seq.blocks.map((b) => (
                    <span key={b} style={{ background: 'rgba(255,255,255,0.06)', padding: '2px 6px', borderRadius: '4px', fontSize: '0.7rem', color: '#fff', fontFamily: 'var(--font-code)' }}>
                      Blk #{b}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

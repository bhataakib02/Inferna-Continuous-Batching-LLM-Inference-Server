import React from 'react';
import { Layers, Database, Cpu, Activity, Zap, Server, ArrowUpRight, ShieldCheck } from 'lucide-react';
import { MetricsSummary, ModelInfo } from '../../types';

interface DashboardViewProps {
  metrics: MetricsSummary;
  modelInfo: ModelInfo | null;
  onNavigate: (tab: any) => void;
}

export const DashboardView: React.FC<DashboardViewProps> = ({ metrics, modelInfo, onNavigate }) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Banner */}
      <div className="glass-card" style={{ padding: '24px', background: 'linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.7) 100%)', borderLeft: '4px solid #00f2fe' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <h2 style={{ fontSize: '1.5rem', color: '#fff', marginBottom: '6px' }}>
              Inferna Continuous-Batching Engine
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', maxWidth: '720px' }}>
              High-throughput LLM inference server featuring iteration-level continuous batching, physical paged KV cache block management, and multi-tenant FIFO/SJF request scheduling.
            </p>
          </div>
          <button className="btn btn-primary" onClick={() => onNavigate('playground')}>
            <Zap size={16} /> Open Streaming Playground
          </button>
        </div>
      </div>

      {/* Metrics Stat Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '16px' }}>
        {/* Card 1: Active Batch Size */}
        <div className="glass-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px' }}>
            <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontWeight: 600 }}>Active Batch Size</span>
            <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'rgba(56, 189, 248, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Layers size={18} color="#38bdf8" />
            </div>
          </div>
          <div style={{ fontSize: '2rem', fontWeight: 800, color: '#fff', fontFamily: 'var(--font-heading)' }}>
            {metrics.active_batch_size} <span style={{ fontSize: '0.9rem', color: 'var(--text-dim)', fontWeight: 400 }}>/ 32 max</span>
          </div>
          <div style={{ marginTop: '8px', height: '6px', background: 'rgba(255,255,255,0.08)', borderRadius: '3px', overflow: 'hidden' }}>
            <div style={{ width: `${(metrics.active_batch_size / 32) * 100}%`, height: '100%', background: 'linear-gradient(90deg, #38bdf8, #00f2fe)', borderRadius: '3px', transition: 'width 0.4s ease' }} />
          </div>
        </div>

        {/* Card 2: Queue Depth */}
        <div className="glass-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px' }}>
            <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontWeight: 600 }}>Queue Depth</span>
            <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'rgba(245, 158, 11, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Cpu size={18} color="#fbbf24" />
            </div>
          </div>
          <div style={{ fontSize: '2rem', fontWeight: 800, color: '#fff', fontFamily: 'var(--font-heading)' }}>
            {metrics.queue_depth} <span style={{ fontSize: '0.9rem', color: 'var(--text-dim)', fontWeight: 400 }}>pending</span>
          </div>
          <div style={{ marginTop: '8px', display: 'flex', gap: '4px' }}>
            <span className="badge badge-info" style={{ fontSize: '0.7rem' }}>Zero Starvation</span>
          </div>
        </div>

        {/* Card 3: KV Cache Utilization */}
        <div className="glass-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px' }}>
            <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontWeight: 600 }}>KV Cache Utilization</span>
            <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'rgba(139, 92, 246, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Database size={18} color="#c084fc" />
            </div>
          </div>
          <div style={{ fontSize: '2rem', fontWeight: 800, color: '#fff', fontFamily: 'var(--font-heading)' }}>
            {(metrics.kv_utilization * 100).toFixed(1)}%
          </div>
          <div style={{ marginTop: '8px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
            {metrics.kv_pages_allocated} blocks allocated ({metrics.kv_pages_free} free)
          </div>
        </div>

        {/* Card 4: Throughput */}
        <div className="glass-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px' }}>
            <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontWeight: 600 }}>Throughput</span>
            <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'rgba(16, 185, 129, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Activity size={18} color="#34d399" />
            </div>
          </div>
          <div style={{ fontSize: '2rem', fontWeight: 800, color: '#fff', fontFamily: 'var(--font-heading)' }}>
            {metrics.tokens_per_second.toFixed(1)} <span style={{ fontSize: '0.9rem', color: 'var(--text-dim)', fontWeight: 400 }}>tok/s</span>
          </div>
          <div style={{ marginTop: '8px', fontSize: '0.75rem', color: '#34d399', display: 'flex', alignItems: 'center', gap: '4px' }}>
            <ArrowUpRight size={14} /> Iteration-level continuous decoding
          </div>
        </div>
      </div>

      {/* Two Column Section */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '24px' }}>
        {/* Model & Architecture Summary */}
        <div className="glass-card" style={{ padding: '24px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '20px' }}>
            <Server size={20} color="#38bdf8" />
            <h3 style={{ fontSize: '1.1rem', color: '#fff' }}>Active Model & Engine Status</h3>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '10px', borderBottom: '1px solid var(--border-subtle)' }}>
              <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>Loaded Model Path</span>
              <span style={{ color: '#fff', fontWeight: 600, fontFamily: 'var(--font-code)', fontSize: '0.85rem' }}>
                {modelInfo?.base_model || 'meta-llama/Llama-3.2-3B'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '10px', borderBottom: '1px solid var(--border-subtle)' }}>
              <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>Quantization Precision</span>
              <span className="badge badge-info">FP16 / INT8 Gated</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '10px', borderBottom: '1px solid var(--border-subtle)' }}>
              <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>Active LoRA Adapter</span>
              <span style={{ color: modelInfo?.active_adapter ? '#c084fc' : 'var(--text-dim)', fontWeight: 600, fontSize: '0.85rem' }}>
                {modelInfo?.active_adapter || 'None (Base Model)'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '10px', borderBottom: '1px solid var(--border-subtle)' }}>
              <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>GPU Memory Allocation</span>
              <span style={{ color: '#fff', fontWeight: 600, fontSize: '0.85rem' }}>
                {metrics.gpu_memory_mb > 0 ? `${metrics.gpu_memory_mb.toFixed(0)} MB` : 'CPU Mode / Shared Memory'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>Physical Block Size</span>
              <span style={{ color: '#fff', fontWeight: 600, fontSize: '0.85rem' }}>16 tokens / block</span>
            </div>
          </div>
        </div>

        {/* Latency Benchmarks Card */}
        <div className="glass-card" style={{ padding: '24px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '20px' }}>
            <Activity size={20} color="#34d399" />
            <h3 style={{ fontSize: '1.1rem', color: '#fff' }}>Latency Metrics (p50 / p99)</h3>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '20px' }}>
            <div style={{ background: 'rgba(3, 7, 18, 0.5)', padding: '16px', borderRadius: '10px', border: '1px solid var(--border-subtle)' }}>
              <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginBottom: '4px' }}>Time to First Token (TTFT)</div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#38bdf8', fontFamily: 'var(--font-heading)' }}>
                {metrics.ttft_p50_ms.toFixed(1)} ms
              </div>
              <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', marginTop: '4px' }}>Target: &lt; 150ms</div>
            </div>

            <div style={{ background: 'rgba(3, 7, 18, 0.5)', padding: '16px', borderRadius: '10px', border: '1px solid var(--border-subtle)' }}>
              <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginBottom: '4px' }}>Time per Output Token (TPOT)</div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#34d399', fontFamily: 'var(--font-heading)' }}>
                {metrics.tpot_p50_ms.toFixed(1)} ms
              </div>
              <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', marginTop: '4px' }}>Target: &lt; 15ms/tok</div>
            </div>
          </div>

          <div style={{ background: 'rgba(56, 189, 248, 0.08)', padding: '12px 16px', borderRadius: '8px', border: '1px solid rgba(56, 189, 248, 0.2)', display: 'flex', alignItems: 'center', gap: '12px' }}>
            <ShieldCheck size={20} color="#38bdf8" />
            <span style={{ fontSize: '0.8rem', color: 'var(--text-main)' }}>
              Batch memory is safely managed by contiguous-gather paged KV buffers with 0 token state bleeding across requests.
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

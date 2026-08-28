import React, { useState } from 'react';
import { Box, CheckCircle2, AlertTriangle, Layers, Trash2 } from 'lucide-react';
import { ModelInfo } from '../../types';
import { InfernaApiService } from '../../services/api';

interface ModelsViewProps {
  modelInfo: ModelInfo | null;
  onRefresh: () => void;
}

export const ModelsView: React.FC<ModelsViewProps> = ({ modelInfo, onRefresh }) => {
  const [loadingAdapter, setLoadingAdapter] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleLoadAdapter = async (adapterName: string) => {
    setLoadingAdapter(adapterName);
    setErrorMsg(null);
    try {
      await InfernaApiService.loadAdapter(adapterName);
      onRefresh();
    } catch (e: any) {
      setErrorMsg(e?.message || 'Failed to load adapter');
    } finally {
      setLoadingAdapter(null);
    }
  };

  const handleUnloadAdapter = async () => {
    setLoadingAdapter('unloading');
    setErrorMsg(null);
    try {
      await InfernaApiService.unloadAdapter();
      onRefresh();
    } catch (e: any) {
      setErrorMsg(e?.message || 'Failed to unload adapter');
    } finally {
      setLoadingAdapter(null);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Banner */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <h2 style={{ fontSize: '1.3rem', color: '#fff', marginBottom: '4px', display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Box color="#38bdf8" /> Base Models & PEFT LoRA Adapters
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              Single-adapter PEFT LoRA lifecycle manager. Load adapter weights dynamically onto the active base model without restarting the engine.
            </p>
          </div>
          <span className="badge badge-info">
            PEFT Gated Protection
          </span>
        </div>
      </div>

      {errorMsg && (
        <div className="badge badge-danger" style={{ padding: '12px 16px', borderRadius: '8px', fontSize: '0.85rem', width: '100%' }}>
          <AlertTriangle size={16} /> {errorMsg}
        </div>
      )}

      {/* Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>
        {/* Base Model Card */}
        <div className="glass-card" style={{ padding: '24px' }}>
          <h3 style={{ fontSize: '1.1rem', color: '#fff', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <CheckCircle2 size={18} color="#34d399" /> Active Base Model
          </h3>

          <div style={{ background: 'rgba(3, 7, 18, 0.6)', padding: '16px', borderRadius: '8px', border: '1px solid var(--border-subtle)', marginBottom: '16px' }}>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>HuggingFace Identifier / Path</div>
            <div style={{ fontSize: '1.1rem', color: '#fff', fontWeight: 700, fontFamily: 'var(--font-code)', marginTop: '4px' }}>
              {modelInfo?.base_model || 'meta-llama/Llama-3.2-3B'}
            </div>
          </div>

          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: 1.6 }}>
            Loaded in FP16 precision. Architecture features Grouped-Query Attention (GQA) with 32 layers and 8 KV heads.
          </div>
        </div>

        {/* Adapters Card */}
        <div className="glass-card" style={{ padding: '24px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
            <h3 style={{ fontSize: '1.1rem', color: '#fff', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Layers size={18} color="#c084fc" /> Discovered LoRA Adapters
            </h3>
            {modelInfo?.active_adapter && (
              <button className="btn btn-danger" style={{ padding: '4px 10px', fontSize: '0.75rem' }} onClick={handleUnloadAdapter}>
                <Trash2 size={14} /> Detach Active
              </button>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {(modelInfo?.adapters || ['code-lora-v1', 'chat-quant-adapter']).map((name) => {
              const isActive = modelInfo?.active_adapter === name;
              const isThisLoading = loadingAdapter === name;
              return (
                <div
                  key={name}
                  style={{
                    background: 'rgba(3, 7, 18, 0.5)',
                    padding: '12px 16px',
                    borderRadius: '8px',
                    border: isActive ? '1px solid #c084fc' : '1px solid var(--border-subtle)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                  }}
                >
                  <div>
                    <div style={{ color: '#fff', fontWeight: 600, fontFamily: 'var(--font-code)', fontSize: '0.9rem' }}>{name}</div>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>Location: ./adapters/{name}</div>
                  </div>

                  {isActive ? (
                    <span className="badge badge-success">ACTIVE</span>
                  ) : (
                    <button
                      className="btn btn-secondary"
                      style={{ padding: '4px 12px', fontSize: '0.75rem' }}
                      onClick={() => handleLoadAdapter(name)}
                      disabled={isThisLoading}
                    >
                      {isThisLoading ? 'Loading...' : 'Attach Adapter'}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};

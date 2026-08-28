import React, { useState } from 'react';
import { Settings, Key, Server, Save, Check } from 'lucide-react';
import { InfernaApiService } from '../../services/api';

export const SettingsView: React.FC = () => {
  const [apiKey, setApiKey] = useState('test-key');
  const [saved, setSaved] = useState(false);

  const handleSaveApiKey = () => {
    InfernaApiService.setApiKey(apiKey);
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Banner */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <h2 style={{ fontSize: '1.3rem', color: '#fff', marginBottom: '4px', display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Settings color="#38bdf8" /> Server Configuration & Settings
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              Environment variable bindings and authentication settings for the Inferna inference server.
            </p>
          </div>
        </div>
      </div>

      {/* Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>
        {/* Authentication Card */}
        <div className="glass-card" style={{ padding: '24px' }}>
          <h3 style={{ fontSize: '1.1rem', color: '#fff', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Key size={18} color="#fbbf24" /> Bearer Token Authentication
          </h3>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div>
              <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '6px', display: 'block' }}>
                API Bearer Key (passed as <code>Authorization: Bearer &lt;key&gt;</code>)
              </label>
              <input
                type="password"
                className="input-field"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
              />
            </div>

            <button className="btn btn-primary" onClick={handleSaveApiKey} style={{ alignSelf: 'flex-start' }}>
              {saved ? <Check size={16} /> : <Save size={16} />} {saved ? 'Key Saved!' : 'Save Key'}
            </button>
          </div>
        </div>

        {/* Environment Vars Summary Card */}
        <div className="glass-card" style={{ padding: '24px' }}>
          <h3 style={{ fontSize: '1.1rem', color: '#fff', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Server size={18} color="#38bdf8" /> Environment Variable Reference (<code>.env</code>)
          </h3>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', fontSize: '0.85rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '6px', borderBottom: '1px solid var(--border-subtle)' }}>
              <span style={{ color: 'var(--text-muted)' }}><code>MODEL_PATH</code></span>
              <span style={{ color: '#fff', fontFamily: 'var(--font-code)' }}>meta-llama/Llama-3.2-3B</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '6px', borderBottom: '1px solid var(--border-subtle)' }}>
              <span style={{ color: 'var(--text-muted)' }}><code>QUANTIZATION</code></span>
              <span style={{ color: '#fff', fontFamily: 'var(--font-code)' }}>fp16</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '6px', borderBottom: '1px solid var(--border-subtle)' }}>
              <span style={{ color: 'var(--text-muted)' }}><code>MAX_BATCH_SIZE</code></span>
              <span style={{ color: '#fff', fontFamily: 'var(--font-code)' }}>32</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '6px', borderBottom: '1px solid var(--border-subtle)' }}>
              <span style={{ color: 'var(--text-muted)' }}><code>BLOCK_SIZE</code></span>
              <span style={{ color: '#fff', fontFamily: 'var(--font-code)' }}>16</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}><code>TOTAL_KV_PAGES</code></span>
              <span style={{ color: '#fff', fontFamily: 'var(--font-code)' }}>1024</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

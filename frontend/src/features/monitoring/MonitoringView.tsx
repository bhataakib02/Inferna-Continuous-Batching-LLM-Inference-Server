import React, { useState, useEffect } from 'react';
import { Activity, Copy, Check, ExternalLink, RefreshCw } from 'lucide-react';
import { InfernaApiService } from '../../services/api';

export const MonitoringView: React.FC = () => {
  const [metricsText, setMetricsText] = useState<string>('');
  const [copied, setCopied] = useState(false);
  const [isLoading, setIsLoading] = useState(false);

  const fetchMetrics = async () => {
    setIsLoading(true);
    const txt = await InfernaApiService.getMetricsText();
    setMetricsText(txt);
    setIsLoading(false);
  };

  useEffect(() => {
    fetchMetrics();
  }, []);

  const handleCopy = () => {
    navigator.clipboard.writeText(metricsText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Banner */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <h2 style={{ fontSize: '1.3rem', color: '#fff', marginBottom: '4px', display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Activity color="#38bdf8" /> Prometheus Metrics Exposition Endpoint
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
              Exposes real-time server runtime metrics in Prometheus text format (FR-17) at <code>/metrics</code>.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '12px' }}>
            <button className="btn btn-secondary" onClick={fetchMetrics} disabled={isLoading}>
              <RefreshCw size={14} className={isLoading ? 'spin' : ''} /> Refresh
            </button>
            <a
              href="http://localhost:9090"
              target="_blank"
              rel="noreferrer"
              className="btn btn-primary"
            >
              Open Prometheus UI <ExternalLink size={14} />
            </a>
          </div>
        </div>
      </div>

      {/* Raw Prometheus Text Feed */}
      <div className="glass-card" style={{ padding: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
          <span style={{ fontSize: '0.9rem', color: '#fff', fontWeight: 600 }}>
            Raw Exposition Format (<code>HTTP GET /metrics</code>)
          </span>
          <button className="btn btn-secondary" style={{ padding: '4px 10px', fontSize: '0.75rem' }} onClick={handleCopy}>
            {copied ? <Check size={14} color="#34d399" /> : <Copy size={14} />} {copied ? 'Copied' : 'Copy Text'}
          </button>
        </div>

        <pre
          style={{
            background: '#030712',
            border: '1px solid var(--border-subtle)',
            borderRadius: '8px',
            padding: '16px',
            fontFamily: 'var(--font-code)',
            fontSize: '0.8rem',
            color: '#38bdf8',
            maxHeight: '480px',
            overflowY: 'auto',
            whiteSpace: 'pre-wrap',
          }}
        >
          {metricsText}
        </pre>
      </div>
    </div>
  );
};

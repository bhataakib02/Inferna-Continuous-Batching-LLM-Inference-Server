import React from 'react';
import { 
  LayoutDashboard, 
  Terminal, 
  Layers, 
  Database, 
  Cpu, 
  Box, 
  Activity, 
  Settings,
  Server,
  Zap
} from 'lucide-react';
import { TabId, HealthStatus } from '../types';

interface LayoutProps {
  activeTab: TabId;
  setActiveTab: (tab: TabId) => void;
  health: HealthStatus | null;
  children: React.ReactNode;
}

export const DashboardLayout: React.FC<LayoutProps> = ({
  activeTab,
  setActiveTab,
  health,
  children,
}) => {
  const navItems: { id: TabId; label: string; icon: React.ReactNode; badge?: string }[] = [
    { id: 'overview', label: 'Overview', icon: <LayoutDashboard size={18} /> },
    { id: 'playground', label: 'Playground', icon: <Terminal size={18} />, badge: 'Stream' },
    { id: 'batching', label: 'Continuous Batching', icon: <Layers size={18} />, badge: 'Engine' },
    { id: 'kv-cache', label: 'Paged KV Cache', icon: <Database size={18} /> },
    { id: 'scheduler', label: 'Scheduler', icon: <Cpu size={18} /> },
    { id: 'models', label: 'Models & Adapters', icon: <Box size={18} /> },
    { id: 'metrics', label: 'Prometheus Metrics', icon: <Activity size={18} /> },
    { id: 'settings', label: 'Settings', icon: <Settings size={18} /> },
  ];

  return (
    <div className="app-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div style={{ padding: '20px 24px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', alignItems: 'center', gap: '12px' }}>
          <div style={{
            width: '36px',
            height: '36px',
            borderRadius: '10px',
            background: 'linear-gradient(135deg, #00f2fe 0%, #4facfe 100%)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: 'var(--neon-glow)'
          }}>
            <Zap size={22} color="#07090e" />
          </div>
          <div>
            <h2 style={{ fontSize: '1.2rem', color: '#fff', margin: 0, fontWeight: 800 }}>INFERNA</h2>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em' }}>
              LLM Batch Server
            </span>
          </div>
        </div>

        <nav style={{ flex: 1, padding: '16px 12px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
          {navItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '12px',
                  padding: '10px 14px',
                  borderRadius: '8px',
                  background: isActive ? 'rgba(56, 189, 248, 0.12)' : 'transparent',
                  color: isActive ? '#38bdf8' : 'var(--text-muted)',
                  border: isActive ? '1px solid rgba(56, 189, 248, 0.3)' : '1px solid transparent',
                  cursor: 'pointer',
                  fontWeight: isActive ? 600 : 400,
                  fontSize: '0.9rem',
                  textAlign: 'left',
                  transition: 'all 0.15s ease',
                  position: 'relative'
                }}
              >
                {item.icon}
                <span style={{ flex: 1 }}>{item.label}</span>
                {item.badge && (
                  <span className="badge badge-info" style={{ fontSize: '0.65rem', padding: '2px 6px' }}>
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Server status footer */}
        <div style={{ padding: '16px', borderTop: '1px solid var(--border-subtle)', background: 'rgba(3, 7, 18, 0.4)' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '8px' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <Server size={14} /> Server Status
            </span>
            <div className={`pulse-dot ${health?.model_loaded ? 'online' : ''}`} />
          </div>
          <div style={{ fontSize: '0.85rem', color: '#fff', fontWeight: 600 }}>
            {health?.model_loaded ? 'Ready (Model Loaded)' : 'Initializing...'}
          </div>
          <div style={{ fontSize: '0.75rem', color: 'var(--text-dim)', marginTop: '4px' }}>
            Uptime: {health ? `${Math.floor(health.uptime_s / 60)}m ${Math.floor(health.uptime_s % 60)}s` : '--'}
          </div>
        </div>
      </aside>

      {/* Main Container */}
      <div className="main-content">
        {/* Top Header Bar */}
        <header className="top-bar">
          <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
            <h1 style={{ fontSize: '1.25rem', color: '#fff', textTransform: 'capitalize' }}>
              {activeTab.replace('-', ' ')}
            </h1>
            <span className="badge badge-success">
              Continuous Batching Enabled
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', background: 'rgba(15, 23, 42, 0.6)', padding: '6px 12px', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Backend:</span>
              <span style={{ fontSize: '0.8rem', color: '#38bdf8', fontFamily: 'var(--font-code)' }}>http://localhost:8000</span>
            </div>
            <a
              href="http://localhost:8000/docs"
              target="_blank"
              rel="noreferrer"
              className="btn btn-secondary"
              style={{ padding: '6px 12px', fontSize: '0.8rem' }}
            >
              API Swagger Docs
            </a>
          </div>
        </header>

        {/* Dynamic Page Content */}
        <main className="page-body animate-fade-in">
          {children}
        </main>
      </div>
    </div>
  );
};

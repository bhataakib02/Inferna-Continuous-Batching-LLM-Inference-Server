import React, { useState, useEffect } from 'react';
import { DashboardLayout } from '../layouts/DashboardLayout';
import { DashboardView } from '../features/dashboard/DashboardView';
import { PlaygroundView } from '../features/playground/PlaygroundView';
import { BatchingView } from '../features/batching/BatchingView';
import { KVCacheView } from '../features/kv-cache/KVCacheView';
import { SchedulerView } from '../features/scheduler/SchedulerView';
import { ModelsView } from '../features/models/ModelsView';
import { MonitoringView } from '../features/monitoring/MonitoringView';
import { SettingsView } from '../features/settings/SettingsView';
import { TabId, HealthStatus, ModelInfo, MetricsSummary } from '../types';
import { InfernaApiService } from '../services/api';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);

  const [metrics] = useState<MetricsSummary>({
    active_batch_size: 12,
    queue_depth: 3,
    kv_utilization: 0.642,
    kv_pages_allocated: 657,
    kv_pages_free: 367,
    gpu_memory_mb: 7240,
    tokens_per_second: 184.5,
    ttft_p50_ms: 112.4,
    tpot_p50_ms: 11.2,
    total_requests: 1420,
  });

  const fetchData = async () => {
    try {
      const h = await InfernaApiService.getHealth();
      setHealth(h);

      const m = await InfernaApiService.getModels();
      setModelInfo(m);
    } catch {
      // fallback
    }
  };

  useEffect(() => {
    fetchData();
    const interval = setInterval(fetchData, 3000);
    return () => clearInterval(interval);
  }, []);

  const renderTabContent = () => {
    switch (activeTab) {
      case 'overview':
        return <DashboardView metrics={metrics} modelInfo={modelInfo} onNavigate={setActiveTab} />;
      case 'playground':
        return <PlaygroundView />;
      case 'batching':
        return <BatchingView />;
      case 'kv-cache':
        return <KVCacheView metrics={metrics} />;
      case 'scheduler':
        return <SchedulerView />;
      case 'models':
        return <ModelsView modelInfo={modelInfo} onRefresh={fetchData} />;
      case 'metrics':
        return <MonitoringView />;
      case 'settings':
        return <SettingsView />;
      default:
        return <DashboardView metrics={metrics} modelInfo={modelInfo} onNavigate={setActiveTab} />;
    }
  };

  return (
    <DashboardLayout activeTab={activeTab} setActiveTab={setActiveTab} health={health}>
      {renderTabContent()}
    </DashboardLayout>
  );
};

export default App;

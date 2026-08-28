export interface GenerateRequest {
  prompt: string;
  max_tokens?: number;
  temperature?: number;
  top_p?: number;
  stream?: boolean;
  adapter?: string | null;
}

export interface GenerateResponse {
  request_id: string;
  text: string;
  finish_reason: 'eos' | 'length' | 'error';
  prompt_tokens: number;
  completion_tokens: number;
  ttft_ms: number;
  total_latency_ms: number;
}

export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  uptime_s: number;
}

export interface ModelInfo {
  base_model: string;
  adapters: string[];
  active_adapter: string | null;
}

export interface MetricsSummary {
  active_batch_size: number;
  queue_depth: number;
  kv_utilization: number;
  kv_pages_allocated: number;
  kv_pages_free: number;
  gpu_memory_mb: number;
  tokens_per_second: number;
  ttft_p50_ms: number;
  tpot_p50_ms: number;
  total_requests: number;
}

export interface StepLogEvent {
  step: number;
  prefill_ids: string[];
  decode_ids: string[];
  active_ids: string[];
  kv_utilization: number;
  timestamp: number;
}

export type TabId = 
  | 'overview' 
  | 'playground' 
  | 'batching' 
  | 'kv-cache' 
  | 'scheduler' 
  | 'models' 
  | 'metrics' 
  | 'settings';

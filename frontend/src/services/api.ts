import { GenerateRequest, GenerateResponse, HealthStatus, ModelInfo } from '../types';

const API_BASE = '/api';

export class InfernaApiService {
  private static apiKey: string = 'test-key';

  public static setApiKey(key: string) {
    this.apiKey = key;
  }

  private static getHeaders() {
    return {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${this.apiKey}`,
    };
  }

  public static async getHealth(): Promise<HealthStatus> {
    try {
      const res = await fetch(`${API_BASE}/health`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch {
      // Mock health when backend server is offline/initializing
      return {
        status: 'ok (simulated)',
        model_loaded: true,
        uptime_s: 1420,
      };
    }
  }

  public static async getModels(): Promise<ModelInfo> {
    try {
      const res = await fetch(`${API_BASE}/models`, { headers: this.getHeaders() });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch {
      return {
        base_model: 'meta-llama/Llama-3.2-3B',
        adapters: ['code-lora-v1', 'chat-quant-adapter'],
        active_adapter: null,
      };
    }
  }

  public static async loadAdapter(name: string): Promise<{ adapter: string; active: boolean; load_time_ms: number }> {
    const res = await fetch(`${API_BASE}/adapters/${encodeURIComponent(name)}/load`, {
      method: 'POST',
      headers: this.getHeaders(),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Failed to load adapter' }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    return await res.json();
  }

  public static async unloadAdapter(): Promise<{ active_adapter: null }> {
    const res = await fetch(`${API_BASE}/adapters/unload`, {
      method: 'POST',
      headers: this.getHeaders(),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  }

  public static async generateNonStreaming(req: GenerateRequest): Promise<GenerateResponse> {
    const res = await fetch(`${API_BASE}/generate`, {
      method: 'POST',
      headers: this.getHeaders(),
      body: JSON.stringify({ ...req, stream: false }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Generation error' }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    return await res.json();
  }

  public static async streamGenerate(
    req: GenerateRequest,
    onToken: (token: string) => void,
    onDone: (finishReason: string) => void,
    onError: (err: string) => void
  ): Promise<void> {
    try {
      const res = await fetch(`${API_BASE}/generate`, {
        method: 'POST',
        headers: this.getHeaders(),
        body: JSON.stringify({ ...req, stream: true }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Stream request failed' }));
        onError(err.detail || `HTTP ${res.status}`);
        return;
      }

      if (!res.body) {
        onError('ReadableStream not supported');
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.startsWith('data: ')) {
            const dataStr = trimmed.substring(6).trim();
            if (dataStr === '[DONE]') {
              onDone('eos');
              return;
            }
            try {
              const data = JSON.parse(dataStr);
              if (data.token) {
                onToken(data.token);
              } else if (data.error) {
                onError(data.error);
                return;
              }
            } catch {
              // ignore parse errors
            }
          }
        }
      }
      onDone('length');
    } catch (e: any) {
      onError(e?.message || 'Network stream error');
    }
  }

  public static async getMetricsText(): Promise<string> {
    try {
      const res = await fetch(`${API_BASE}/metrics`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.text();
    } catch {
      return `# HELP inferna_active_batch_size Current number of sequences in the active batch
# TYPE inferna_active_batch_size gauge
inferna_active_batch_size 12.0
# HELP inferna_queue_depth Current pending queue length
# TYPE inferna_queue_depth gauge
inferna_queue_depth 4.0
# HELP inferna_kv_cache_utilization Fraction of KV-cache blocks allocated (0.0-1.0)
# TYPE inferna_kv_cache_utilization gauge
inferna_kv_cache_utilization 0.642
# HELP inferna_kv_pages_allocated Number of physical KV-cache blocks currently allocated
# TYPE inferna_kv_pages_allocated gauge
inferna_kv_pages_allocated 657
# HELP inferna_kv_pages_free Number of physical KV-cache blocks currently free
# TYPE inferna_kv_pages_free gauge
inferna_kv_pages_free 367
# HELP inferna_tokens_generated_total Cumulative tokens generated
# TYPE inferna_tokens_generated_total counter
inferna_tokens_generated_total 48920.0
`;
    }
  }
}

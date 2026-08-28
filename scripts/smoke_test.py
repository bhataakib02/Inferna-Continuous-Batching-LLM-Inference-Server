"""Smoke test: runs engine with real GPT-2 model to verify end-to-end functionality."""
import os
import time

os.environ['USE_TF'] = '0'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['MODEL_PATH'] = 'gpt2'
os.environ['QUANTIZATION'] = 'fp16'
os.environ['API_KEY'] = 'test-key'

print('=== Inferna Smoke Test (GPT-2, CPU) ===')
print()

from src.engine.engine import InferenceEngine
engine = InferenceEngine(model_path='gpt2', quantization='fp16')
print('1. Loading model...')
engine.load()
print(f'   OK - loaded in {engine.load_time_s:.1f}s ({engine.memory_footprint_mb:.0f} MB)')

print()
print('2. Testing generate_complete (greedy)...')
start = time.perf_counter()
text, pt, ct, reason = engine.generate_complete('Once upon a time', max_tokens=15, temperature=0.0, top_p=1.0)
latency = (time.perf_counter() - start) * 1000
print(f'   Prompt: "Once upon a time"')
print(f'   Output: "{text}"')
print(f'   Tokens: {pt} prompt + {ct} completion, finish={reason}')
print(f'   Latency: {latency:.0f}ms')

print()
print('3. Testing batched prefill + decode_step...')
from src.scheduler.request import Sequence, SequenceState, SamplingParams
seq = Sequence(
    id='test-seq-1',
    prompt_tokens=engine.tokenize('Hello world'),
    max_tokens=5,
    sampling_params=SamplingParams(temperature=0.0, top_p=1.0),
    arrival_time=time.time(),
)
seq.state = SequenceState.PREFILLING
engine.prefill([seq])
seq.state = SequenceState.DECODING
print('   Prefill done. Decoding 5 tokens...')
for i in range(5):
    tokens = engine.decode_step([seq])
    token_id = tokens[seq.id]
    seq.append_token(token_id)
    token_text = engine.decode_tokens([token_id])
    print(f'   Step {i+1}: token_id={token_id} -> "{token_text}"')

print()
print('4. Testing KV-cache eviction...')
engine.evict_kv_cache(seq.id)
print('   OK - KV cache freed')

print()
print('=== ALL SMOKE TESTS PASSED ===')

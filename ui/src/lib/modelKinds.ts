// Model kinds the API can train. A model's kind follows from its base model
// (mirrors src/domain/laya_models.py), so it is never stored separately.

export type ModelKind = 'llm' | 'laya'

export const LLM_BASE_MODEL_OPTIONS = [
  'HuggingFaceTB/SmolLM2-360M',
  'HuggingFaceTB/SmolLM2-1.7B',
  'Qwen/Qwen2.5-0.5B',
  'Qwen/Qwen2.5-1.5B',
  'microsoft/phi-2',
  'google/gemma-2-2b',
  'meta-llama/Llama-3.2-1B',
  'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
]

// Laya checkpoint aliases resolved by the `laya` package on the training job.
export const LAYA_BASE_MODEL_OPTIONS: { value: string; label: string }[] = [
  { value: 'laya-typed-decisions', label: 'Laya · typed decisions (recommended)' },
  { value: 'laya', label: 'Laya · English' },
  { value: 'laya-multilingual', label: 'Laya · multilingual' },
]

export const LLM_BACKEND_OPTIONS = ['k8s', 'kaggle', 'runpod', 'vastai'] as const
// Laya jobs must write their checkpoint to S3 (src/domain/laya_models.py LAYA_BACKENDS).
export const LAYA_BACKEND_OPTIONS = ['runpod', 'vastai', 'k8s'] as const

export const DEFAULT_BASE_MODEL: Record<ModelKind, string> = {
  llm: 'HuggingFaceTB/SmolLM2-360M',
  laya: 'laya-typed-decisions',
}

export const DEFAULT_BACKEND: Record<ModelKind, string> = {
  llm: 'k8s',
  laya: 'runpod',
}

export function modelKindOf(baseModel: string | null | undefined): ModelKind {
  const value = (baseModel ?? '').trim().toLowerCase()
  return LAYA_BASE_MODEL_OPTIONS.some(o => o.value === value) ? 'laya' : 'llm'
}

export function backendOptionsFor(kind: ModelKind): readonly string[] {
  return kind === 'laya' ? LAYA_BACKEND_OPTIONS : LLM_BACKEND_OPTIONS
}

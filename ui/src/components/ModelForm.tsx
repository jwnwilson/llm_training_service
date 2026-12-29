import { useForm, Controller } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import type { TrainingModel, TrainingModelConfig } from '@/types'
import { Button } from './ui/button'
import { Input } from './ui/input'
import { Label } from './ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './ui/select'
import { Combobox } from './ui/combobox'
import {
  DEFAULT_BACKEND,
  DEFAULT_BASE_MODEL,
  LAYA_BASE_MODEL_OPTIONS,
  LLM_BASE_MODEL_OPTIONS,
  backendOptionsFor,
  modelKindOf,
  type ModelKind,
} from '@/lib/modelKinds'

const LAYA_DEFAULT_EPOCHS = 4

const schema = z
  .object({
    model_kind: z.enum(['llm', 'laya']),
    name: z.string().min(1, 'Name is required'),
    description: z.string().default(''),
    base_model: z.string().min(1, 'Base model is required'),
    train_data: z.string().min(1, 'Training data path is required'),
    eval_data: z.string().min(1, 'Eval data path is required'),
    epochs: z.coerce.number().int().min(1),
    patience: z.coerce.number().int().min(1),
    warmup_ratio: z.coerce.number().min(0).max(1),
    remote_backend: z.string().min(1),
    skip_generate: z.boolean().default(false),
  })
  .superRefine((values, ctx) => {
    if (values.model_kind === 'laya' && modelKindOf(values.base_model) !== 'laya') {
      ctx.addIssue({ code: 'custom', path: ['base_model'], message: 'Choose a Laya base model' })
    }
    if (!backendOptionsFor(values.model_kind).includes(values.remote_backend)) {
      ctx.addIssue({
        code: 'custom',
        path: ['remote_backend'],
        message: values.model_kind === 'laya'
          ? `Laya trains on ${backendOptionsFor('laya').join(', ')}`
          : 'Select a backend',
      })
    }
  })

type FormValues = z.input<typeof schema>

interface ModelFormProps {
  defaultValues?: Partial<TrainingModel>
  onSubmit: (values: TrainingModelConfig) => void
  isSubmitting?: boolean
}

const DEFAULTS: FormValues = {
  model_kind: 'llm',
  name: '',
  description: '',
  base_model: DEFAULT_BASE_MODEL.llm,
  train_data: 'data/train.jsonl',
  eval_data: 'data/eval.jsonl',
  epochs: 5,
  patience: 3,
  warmup_ratio: 0.05,
  remote_backend: DEFAULT_BACKEND.llm,
  skip_generate: false,
}

const MODEL_KIND_LABELS: Record<ModelKind, string> = {
  llm: 'Language model (SmolLM, Qwen, …)',
  laya: 'Laya decision model',
}

function Field({ label, error, children, hint }: { label: string; error?: string; children: React.ReactNode; hint?: string }) {
  return (
    <div className="flex flex-col gap-2">
      <Label>{label}</Label>
      {children}
      {hint && !error && (
        <p className="font-['Outfit'] text-[0.78rem] text-[#6b6b6b]">{hint}</p>
      )}
      {error && (
        <p className="font-['IBM_Plex_Mono'] text-[0.7rem] uppercase tracking-[0.12em] text-[#7f1d1d]">
          {error}
        </p>
      )}
    </div>
  )
}

function FormSection({ num, title, children }: { num: string; title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-5">
      <div className="flex items-center gap-3">
        <span className="ed-step-circle ed-step-circle--active text-[0.7rem]">{num}</span>
        <h2 className="font-['DM_Serif_Display'] text-[1.3rem] text-[#1a1a1a]">{title}</h2>
      </div>
      <div className="pl-11 flex flex-col gap-5">
        {children}
      </div>
    </section>
  )
}

function initialValues(defaultValues?: Partial<TrainingModel>): FormValues {
  if (!defaultValues) return DEFAULTS
  const merged = { ...DEFAULTS, ...defaultValues } as FormValues
  // The form's model type always follows the stored base model.
  return { ...merged, model_kind: modelKindOf(merged.base_model) }
}

export function ModelForm({ defaultValues, onSubmit, isSubmitting = false }: ModelFormProps) {
  const { register, handleSubmit, control, watch, setValue, formState: { errors } } = useForm<FormValues>({
    resolver: zodResolver(schema),
    defaultValues: initialValues(defaultValues),
  })
  const modelKind = watch('model_kind')
  const isLaya = modelKind === 'laya'

  function changeKind(kind: ModelKind) {
    setValue('model_kind', kind)
    setValue('base_model', DEFAULT_BASE_MODEL[kind], { shouldValidate: true })
    setValue('remote_backend', DEFAULT_BACKEND[kind], { shouldValidate: true })
    if (kind === 'laya') setValue('epochs', LAYA_DEFAULT_EPOCHS)
  }

  function submit(values: FormValues) {
    // model_kind follows from base_model on the API; it is not a stored field.
    const config: Partial<FormValues> = { ...values }
    delete config.model_kind
    onSubmit(config as unknown as TrainingModelConfig)
  }

  return (
    <form onSubmit={handleSubmit(submit)} className="flex flex-col gap-10">
      <FormSection num="01" title="Identity">
        <Field label="Name" error={errors.name?.message}>
          <Input {...register('name')} placeholder="my-experiment" />
        </Field>
        <Field label="Description" hint="Optional human-readable summary.">
          <Input {...register('description')} placeholder="A short description of the experiment" />
        </Field>
      </FormSection>

      <hr className="ed-rule m-0" />

      <FormSection num="02" title="Architecture & data">
        <Field
          label="Model type"
          hint={isLaya
            ? 'Laya scores the actions available in the scene instead of generating text. It trains on generated Laya rows and is exported only if group accuracy ≥ 85% and ECE ≤ 0.15.'
            : 'A causal language model fine-tuned to emit the pet action as JSON.'}
        >
          <Select value={modelKind} onValueChange={v => changeKind(v as ModelKind)}>
            <SelectTrigger aria-label="Model type">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {(Object.keys(MODEL_KIND_LABELS) as ModelKind[]).map(kind => (
                <SelectItem key={kind} value={kind}>{MODEL_KIND_LABELS[kind]}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <Field label="Base model" error={errors.base_model?.message}>
          <Controller
            name="base_model"
            control={control}
            render={({ field }) =>
              isLaya ? (
                <Select value={field.value} onValueChange={field.onChange} disabled={field.disabled}>
                  <SelectTrigger onBlur={field.onBlur} ref={field.ref} aria-label="Base model">
                    <SelectValue placeholder="Select a Laya checkpoint" />
                  </SelectTrigger>
                  <SelectContent>
                    {LAYA_BASE_MODEL_OPTIONS.map(opt => (
                      <SelectItem key={opt.value} value={opt.value}>{opt.label}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              ) : (
                <Combobox
                  id="base_model"
                  value={field.value ?? ''}
                  onChange={field.onChange}
                  options={LLM_BASE_MODEL_OPTIONS}
                  placeholder={DEFAULT_BASE_MODEL.llm}
                  disabled={field.disabled}
                />
              )
            }
          />
        </Field>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          <Field label="Training data path" error={errors.train_data?.message}>
            <Input {...register('train_data')} />
          </Field>
          <Field label="Eval data path" error={errors.eval_data?.message}>
            <Input {...register('eval_data')} />
          </Field>
        </div>
      </FormSection>

      <hr className="ed-rule m-0" />

      <FormSection num="03" title="Hyperparameters">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          <Field label="Epochs" error={errors.epochs?.message}>
            <Input type="number" {...register('epochs')} />
          </Field>
          {!isLaya && (
            <>
              <Field label="Patience" error={errors.patience?.message}>
                <Input type="number" {...register('patience')} />
              </Field>
              <Field label="Warmup ratio" error={errors.warmup_ratio?.message}>
                <Input type="number" step="0.01" {...register('warmup_ratio')} />
              </Field>
            </>
          )}
        </div>
      </FormSection>

      <hr className="ed-rule m-0" />

      <FormSection num="04" title="Execution">
        <Field
          label="Remote backend"
          error={errors.remote_backend?.message}
          hint={isLaya ? 'Fine-tuning Laya needs a GPU: runpod or vastai. k8s runs on the Pi cluster CPU and is very slow.' : undefined}
        >
          <Controller
            name="remote_backend"
            control={control}
            render={({ field }) => (
              <Select value={field.value} onValueChange={field.onChange} disabled={field.disabled}>
                <SelectTrigger onBlur={field.onBlur} ref={field.ref} aria-label="Remote backend">
                  <SelectValue placeholder="Select backend" />
                </SelectTrigger>
                <SelectContent>
                  {backendOptionsFor(modelKind).map(opt => (
                    <SelectItem key={opt} value={opt}>{opt}</SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          />
        </Field>
        <label className="flex items-center gap-3 cursor-pointer select-none">
          <input
            type="checkbox"
            id="skip_generate"
            {...register('skip_generate')}
            className="h-4 w-4 accent-[#1a1a1a]"
          />
          <span className="font-['Outfit'] text-[0.92rem] text-[#1a1a1a]">
            Skip dataset generation
          </span>
          <span className="font-['Outfit'] text-[0.82rem] text-[#6b6b6b]">
            — reuse existing data referenced above
          </span>
        </label>
      </FormSection>

      <div className="pt-2 flex items-center gap-3">
        <Button type="submit" disabled={isSubmitting} size="lg">
          {isSubmitting ? 'Saving' : 'Save model'}
        </Button>
        <span className="font-['Outfit'] text-[0.82rem] text-[#6b6b6b]">
          Saved as a draft until you trigger your first run.
        </span>
      </div>
    </form>
  )
}

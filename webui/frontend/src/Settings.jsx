import LoraBrowser from './LoraBrowser.jsx';
import AutostartSetting from './AutostartSetting.jsx';
import DiagExport from './DiagExport.jsx';
import NetworkSettings from './NetworkSettings.jsx';
import { UpdateSetting } from './UpdateCheck.jsx';
import ArrowDropDownRounded from '@mui/icons-material/ArrowDropDownRounded';
import CodeRounded from '@mui/icons-material/CodeRounded';
import ExpandMoreRounded from '@mui/icons-material/ExpandMoreRounded';
import FolderOutlined from '@mui/icons-material/FolderOutlined';
import LockOutlined from '@mui/icons-material/LockOutlined';
import RestartAltRounded from '@mui/icons-material/RestartAltRounded';
import SearchOffRounded from '@mui/icons-material/SearchOffRounded';
import TuneRounded from '@mui/icons-material/TuneRounded';
import UndoRounded from '@mui/icons-material/UndoRounded';
import VisibilityOffRounded from '@mui/icons-material/VisibilityOffRounded';
import VisibilityRounded from '@mui/icons-material/VisibilityRounded';
import WarningAmberRounded from '@mui/icons-material/WarningAmberRounded';
import Alert from '@mui/material/Alert';
import Autocomplete from '@mui/material/Autocomplete';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Checkbox from '@mui/material/Checkbox';
import Chip from '@mui/material/Chip';
import Divider from '@mui/material/Divider';
import IconButton from '@mui/material/IconButton';
import InputAdornment from '@mui/material/InputAdornment';
import MenuItem from '@mui/material/MenuItem';
import Skeleton from '@mui/material/Skeleton';
import Slider from '@mui/material/Slider';
import Switch from '@mui/material/Switch';
import TextField from '@mui/material/TextField';
import ToggleButton from '@mui/material/ToggleButton';
import ToggleButtonGroup from '@mui/material/ToggleButtonGroup';
import Typography from '@mui/material/Typography';
import { useEffect, useEffectEvent, useState } from 'react';
import { createPortal } from 'react-dom';
import { cardSurface, mono } from './theme.jsx';
import { PermissionsAlert, PermissionsDialog } from './PermissionsHelp.jsx';
import { Empty, Info, SearchField, srOnly } from './ui.jsx';
import { api, count, profileProblem, profileUrl } from './util.js';

const isNumber = (option) => option.kind === 'int' || option.kind === 'number';
const range = (option) => option.lo != null && option.hi != null && `${count(option.lo)} – ${count(option.hi)}`;

const VOCAB_BLOCKS = [
  { id: 'en', label: 'English / code (base)' },
  { id: 'eu', label: 'European' },
  { id: 'ru', label: 'Cyrillic' },
  { id: 'zh', label: 'Chinese' },
  { id: 'ja', label: 'Japanese' },
  { id: 'ko', label: 'Korean' },
  { id: 'ar', label: 'Arabic / Persian' },
  { id: 'other', label: 'Other scripts' },
];
const VOCAB_ORDER = new Map(VOCAB_BLOCKS.map((b, i) => [b.id, i]));
const VOCAB_ALIASES = { cyrillic: 'ru', cn: 'zh', jp: 'ja', kr: 'ko', fa: 'ar' };

function parseVocabFilter(raw) {
  const s = (raw ?? '').trim().toLowerCase();
  if (!s || s === 'all') return ['all'];
  const picked = new Set(['en']);
  for (const part of s.split('+')) {
    const t = VOCAB_ALIASES[part.trim()] ?? part.trim();
    if (t === 'all') return ['all'];
    if (VOCAB_ORDER.has(t)) picked.add(t);
  }
  return [...picked].sort((a, b) => VOCAB_ORDER.get(a) - VOCAB_ORDER.get(b));
}

function nextVocabFilter(prev, nextArr) {
  if (!prev.includes('all') && nextArr.includes('all')) return 'all';
  const picked = new Set(nextArr.filter((t) => t !== 'all' && VOCAB_ORDER.has(t)));
  if (picked.size === 0) return 'en';
  picked.add('en');
  return [...picked].sort((a, b) => VOCAB_ORDER.get(a) - VOCAB_ORDER.get(b)).join('+');
}

const DEPRECATED_FLAGS = new Set([
  'capacity',
  'lm-head-lora',
  'lm-head-lora-scale',
  'mtp-lut-mode',
  'mtp-calib-cache-file',
  'mtp-verify-latencies',
  'mtp-alpha',
  'mtp-beta',
  'mtp-bias',
  'mtp-lut-step-penalty',
  'mtp-ema-decay',
  'capture-dir',
]);

const DEPRECATED_ALIASES = new Set(['capacity', 'lm-head-lora', 'lm-head-lora-scale']);
const DEPRECATED_NON_ALIAS_FLAGS = [...DEPRECATED_FLAGS].filter((f) => !DEPRECATED_ALIASES.has(f));

const HIDDEN_BY_ARCH = {
  mistral5: new Set([
    'ngram',
    'ngram-cache-rows',
    'ngram-in-ram',
    'gdn-precision',
    'rope-yarn-factor',
    'literal-tags',
    'think-close-on-call',
  ]),
};

const QUICK_GROUPS = [
  {
    id: 'quick-model',
    title: 'Model & Adapter',
    subtitle: 'Model weights, optional vision tower, and LoRA adapter.',
    keys: ['weights', 'vision', 'lora', 'lora-scale'],
  },
  {
    id: 'quick-capacity',
    title: 'Capacity & Concurrency',
    subtitle: 'Concurrent request slots, context limits, and KV cache precision.',
    keys: ['total-slots', 'slot-capacity', 'total-capacity', 'kv-cache', 'rope-yarn-factor'],
  },
  {
    id: 'quick-cache',
    title: 'Prompt Cache',
    subtitle: 'Reuse repeated prompt prefixes in RAM and optionally on disk.',
    keys: ['prompt-cache', 'prompt-cache-gib', 'prompt-cache-ram-margin-gib', 'prompt-cache-write-gib-per-hour', 'prompt-cache-idle-s', 'prompt-cache-dir'],
  },
  {
    id: 'quick-server',
    title: 'Server & Behavior',
    subtitle: 'Network listener, authentication, model naming, and draft vocabulary filter.',
    keys: ['host', 'port', 'api-key', 'model-id', 'model-aliases', 'mtp-vocab-filter'],
  },
  {
    id: 'quick-sampling',
    title: 'Sampling Defaults',
    subtitle: 'Applied only when an API request omits sampling parameters.',
    keys: [
      'temperature',
      'top-p',
      'top-k',
      'min-p',
      'presence-penalty',
      'frequency-penalty',
      'repetition-penalty',
      'penalty-last-n',
    ],
  },
];

const ADVANCED_GROUPS = [
  {
    id: 'adv-model-files',
    title: 'Model Internals',
    subtitle: 'Tokenizer and companion n-gram table paths (set automatically by downloads).',
    keys: ['tokenizer', 'ngram'],
  },
  {
    id: 'adv-memory',
    title: 'Memory & Scheduling',
    subtitle: 'Cache precision, chunking, and multi-slot prefill fairness.',
    keys: [
      'gdn-precision',
      'attention-precision',
      'chunk',
      'chunk-shared',
      'prefill-yield',
      'share-running-prefill',
      'low-memory',
    ],
  },
  {
    id: 'adv-cache-tuning',
    title: 'Prompt, N-gram & Vision Tuning',
    subtitle: 'Eviction, disk budgets, checkpoints, n-gram memory, and image decoding limits.',
    keys: [
      'prefix-index',
      'prompt-cache-disk-free-gib',
      'prompt-cache-checkpoints',
      'prompt-cache-delta-max-tokens',
      'ngram-cache-rows',
      'ngram-in-ram',
      'vision-preprocess-limit',
    ],
  },
  {
    id: 'adv-speculative',
    title: 'Speculative Decoding & Heads',
    subtitle: 'MTP draft heads, suffix drafting, and screened output head settings.',
    keys: [
      'mtp',
      'mtp-draft',
      'mtp-gate-rule',
      'sampled-gate',
      'mtp-speculative',
      'mtp-margin',
      'mtp-escalating-margin',
      'mtp-margin-slope',
      'mtp-calib',
      'mtp-calib-cache',
      'suffix-draft',
      'suffix-draft-max',
      'suffix-min-match',
      'draft-head-2stage',
      'lm-head-2stage',
    ],
  },
  {
    id: 'adv-guards',
    title: 'Reasoning & Tool Guards',
    subtitle: 'Loop detection, end-of-turn protection, tag parsing, and preset specs.',
    keys: [
      'thinking',
      'thinking-cap',
      'thinking-cap-grace',
      'think-nudge',
      'think-nudge-rate',
      'think-nudge-min-tokens',
      'think-nudge-wording',
      'think-end-guard',
      'text-end-guard',
      'think-close-on-call',
      'think-loop-abort',
      'tool-loop-guard',
      'literal-tags',
      'uncensor-spec',
    ],
  },
  {
    id: 'adv-server',
    title: 'Server & Logging',
    subtitle: 'Request read timeouts and structured log output.',
    keys: ['request-read-timeout-s', 'log-level', 'log-format'],
  },
];

const OPTION_META = {
  // Quick: Model & Adapter
  weights: { label: 'Model weights', desc: 'Path to the converted .faf model weights file.', wide: true },
  tokenizer: { label: 'Tokenizer', desc: 'Path to tokenizer.json matching this model.', wide: true },
  ngram: { label: 'N-gram table', desc: 'Path to the companion n-gram lookup table file.', wide: true },
  lora: {
    label: 'LoRA adapter',
    desc: 'Optional adapter folder to adjust model style or behavior without replacing the base weights.',
    wide: true,
    aliases: ['lm-head-lora'],
  },
  'lora-scale': {
    label: 'LoRA strength',
    desc: 'How strongly the selected LoRA adapter affects responses (1 = standard, 0 = no effect).',
    unit: '×',
    wide: true,
    aliases: ['lm-head-lora-scale'],
  },
  vision: { label: 'Vision tower', desc: 'Path to vision.faf / vision.strixw to enable image input (off = disabled).' },

  // Quick: Capacity & Concurrency
  'total-slots': { label: 'Concurrent slots', desc: 'Number of requests the server can process at the same time.', unit: 'slots' },
  'slot-capacity': {
    label: 'Context per slot',
    desc: 'Maximum token history allowed for a single conversation.',
    unit: 'tokens',
    aliases: ['capacity'],
  },
  'total-capacity': {
    label: 'Total shared capacity',
    desc: 'Global token pool ceiling across all slots combined (0 = unconstrained).',
    unit: 'tokens',
  },
  'rope-yarn-factor': { label: 'Context extension (YaRN)', desc: 'Multiplies trained context length (1 = standard trained range).', unit: '×' },

  // Quick: Prompt Cache
  'prompt-cache': {
    label: 'Prompt cache mode',
    desc: 'Store reused prompt states in RAM + disk, RAM only, or turn caching off.',
    choicesLabel: {
      on: 'on (RAM + disk)',
      ram: 'ram (RAM only)',
      off: 'off (disabled)',
    },
  },
  'prompt-cache-gib': { label: 'Disk cache size limit', desc: 'Maximum space used for saved prompts on disk (0 disables caching).', unit: 'GiB' },
  'prompt-cache-dir': { label: 'Disk cache folder', desc: 'Directory where saved prompt cache entries are written.', wide: true },

  // Quick: Server & Behavior
  host: { label: 'Listen address', desc: 'Network interface address the API server binds to.' },
  port: { label: 'Server port', desc: 'TCP port the OpenAI-compatible API listens on.' },
  'api-key': { label: 'API key', desc: 'Optional bearer token required on API requests (leave off for no auth).' },
  'model-id': { label: 'Model ID', desc: 'Primary model name reported by /v1/models.' },
  'model-aliases': { label: 'Model aliases', desc: 'Comma-separated extra names accepted by the API (off = none).' },
  thinking: { label: 'Thinking by default', desc: 'Enable reasoning blocks when a request does not specify one.' },
  'thinking-cap': { label: 'Default thinking cap', desc: 'Maximum reasoning tokens per reply when unspecified (0 = no cap).', unit: 'tokens' },
  'mtp-vocab-filter': { label: 'Draft vocabulary filter', desc: 'Limit fast draft tokens to selected languages without changing final output.' },

  // Advanced: Sampling Defaults
  temperature: { label: 'Temperature', desc: 'Randomness of sampling when omitted by the request (0 = greedy).' },
  'top-p': { label: 'Top-p', desc: 'Nucleus sampling probability cutoff when omitted by the request.' },
  'top-k': { label: 'Top-k', desc: 'Consider only the k most likely tokens (0 = off).' },
  'min-p': { label: 'Min-p', desc: 'Drop tokens below min-p × top token probability (0 = off).' },
  'presence-penalty': { label: 'Presence penalty', desc: 'Discourage repeating tokens that already appeared in the reply.' },
  'frequency-penalty': { label: 'Frequency penalty', desc: 'Penalize tokens proportionally to how often they already appeared.' },
  'repetition-penalty': { label: 'Repetition penalty', desc: 'Scale logits of repeated generated tokens (1 = off).' },
  'penalty-last-n': { label: 'Penalty window', desc: 'Recent generated tokens checked by penalties (0 = entire reply).', unit: 'tokens' },

  // Advanced: Memory & Scheduling
  'kv-cache': { label: 'KV cache precision', desc: 'Quantized q8 uses ~56% of bf16 memory for attention cache.' },
  'gdn-precision': { label: 'GDN prefill precision', desc: 'Numeric precision used for linear-attention state products.' },
  'attention-precision': { label: 'Attention prefill precision', desc: 'Numeric precision used for prefill P × V products.' },
  chunk: { label: 'Prefill chunk size', desc: 'Maximum tokens processed per prefill slice when solo.', unit: 'tokens' },
  'chunk-shared': { label: 'Shared prefill chunk', desc: 'Smaller chunk while other slots decode (0 = always full chunk).', unit: 'tokens' },
  'prefill-yield': { label: 'Prefill yield batches', desc: 'Decode verify steps run between concurrent prefill chunks.' },
  'share-running-prefill': { label: 'Share running prefill', desc: 'Reuse an in-flight prefill prefix (>= 1,024 tokens) from another slot.' },
  'low-memory': { label: 'Low-memory behavior', desc: 'Adapt RAM caches downward at startup or fail when headroom is short.' },

  // Advanced: Prompt, N-gram & Vision Tuning
  'prefix-index': { label: 'GPU prefix index', desc: 'Share page-aligned KV prefixes across active requests.' },
  'prompt-cache-ram-margin-gib': { label: 'RAM headroom margin', desc: 'Keep at least this much free host RAM when caching.', unit: 'GiB' },
  'prompt-cache-idle-s': { label: 'Idle flush delay', desc: 'Flush idle RAM entries to disk after this delay (0 = evict-only, write only on RAM pressure or shutdown).', unit: 's', wide: true },
  'prompt-cache-write-gib-per-hour': { label: 'Disk write budget', desc: 'Maximum disk cache write rate per hour (0 = unlimited).', unit: 'GiB/h' },
  'prompt-cache-disk-free-gib': { label: 'Minimum free disk space', desc: 'Stop writing cache files when disk free space drops below this.', unit: 'GiB' },
  'prompt-cache-checkpoints': { label: 'Checkpoints per chain', desc: 'How many intermediate prompt checkpoints to retain per conversation.' },
  'prompt-cache-delta-max-tokens': { label: 'Delta save limit', desc: 'Store incremental deltas up to this size (0 = save whole entries).', unit: 'tokens' },
  'ngram-cache-rows': { label: 'N-gram LRU cache', desc: 'Rows cached in RAM when n-gram table is read from disk (0 = none).' },
  'ngram-in-ram': { label: 'Pin n-gram table in RAM', desc: 'Keep the entire n-gram table resident in host memory.' },
  'vision-preprocess-limit': { label: 'Vision concurrency limit', desc: 'Maximum images decoded and packed at once before returning 503.' },

  // Advanced: Speculative Decoding & Heads
  mtp: { label: 'MTP drafting', desc: 'Enable multi-token prediction drafts for faster generation.' },
  'mtp-draft': { label: 'Max MTP drafts', desc: 'Maximum draft tokens proposed per verification step.' },
  'mtp-gate-rule': { label: 'Greedy gate rule', desc: 'How greedy decoding decides when to stop chaining drafts.' },
  'sampled-gate': { label: 'Sampled gate rule', desc: 'How sampled decoding decides when to stop chaining drafts.' },
  'mtp-speculative': { label: 'Speculative sampling', desc: 'Exact lossless speculative sampling when temperature > 0.' },
  'mtp-margin': { label: 'MTP logit margin', desc: 'Minimum confidence margin needed to propose another draft token.' },
  'mtp-escalating-margin': { label: 'Escalating margin', desc: 'Increase required draft confidence at deeper draft positions.' },
  'mtp-margin-slope': { label: 'Escalating margin slope', desc: 'Extra margin required per additional draft step.' },
  'mtp-calib': { label: 'MTP startup calibration', desc: 'Measure draft/verify timing automatically on server start.' },
  'mtp-calib-cache': { label: 'Cache MTP calibration', desc: 'Save measured MTP timing profiles to disk across restarts.' },
  'suffix-draft': { label: 'Suffix drafting', desc: 'Draft continuations from earlier repeated sequences in context.' },
  'suffix-draft-max': { label: 'Max suffix drafts', desc: 'Maximum suffix tokens proposed per verify step (1–15).', unit: 'tokens' },
  'suffix-min-match': { label: 'Minimum suffix match', desc: 'Shortest backward match required to trigger a suffix draft.', unit: 'tokens' },
  'draft-head-2stage': { label: '2-stage draft head', desc: 'Fast shortlisted draft scoring (keeps final output unchanged).' },
  'lm-head-2stage': { label: '2-stage verify head', desc: 'Fast screened verify scoring with exact rescoring on candidates.' },

  // Advanced: Reasoning & Tool Guards
  'thinking-cap-grace': { label: 'Thinking cap grace', desc: 'Extra tokens allowed to finish a sentence after hitting the cap.', unit: 'tokens' },
  'think-nudge': { label: 'Thinking loop nudge', desc: 'Prompt the model to move on when thinking becomes repetitive.' },
  'think-nudge-rate': { label: 'Nudge repeat threshold', desc: 'Fraction of repeated 8-grams in recent thinking that triggers a nudge.' },
  'think-nudge-min-tokens': { label: 'Nudge minimum tokens', desc: 'Minimum thinking tokens before repeat detection can trigger.', unit: 'tokens' },
  'think-nudge-wording': { label: 'Nudge phrasing', desc: 'Instruction style inserted on the first loop nudge.' },
  'think-end-guard': { label: 'Thinking end guard', desc: 'Prevent premature stop while a think block or tool call is open.' },
  'text-end-guard': { label: 'Text end guard', desc: 'Prevent premature stop on clearly cut-off text or fences.' },
  'think-close-on-call': { label: 'Close think on tool call', desc: 'Auto-close an open think block when a tool call begins.' },
  'think-loop-abort': { label: 'Abort thinking loops', desc: 'Stop generation if thinking stays stuck in a loop after nudges.' },
  'tool-loop-guard': { label: 'Abort tool call loops', desc: 'Stop and drop an incomplete tool call stuck repeating tokens.' },
  'literal-tags': { label: 'Literal inline tags', desc: 'Treat mid-line or fenced </think> and <tool_call> tags as plain text.' },
  'uncensor-spec': { label: 'Uncensor spec', desc: 'Path to uncensor_spec.json, or "builtin" to use the embedded preset.', wide: true },

  // Advanced: Server & Logging
  'request-read-timeout-s': { label: 'Request read timeout', desc: 'Idle timeout while receiving an incoming request body.', unit: 's' },
  'log-level': { label: 'Log level', desc: 'Minimum severity written to server logs.' },
  'log-format': { label: 'Log format', desc: 'Human-readable text or structured JSON log lines.' },
};

const QUICK_KEY_SET = new Set(QUICK_GROUPS.flatMap((g) => g.keys));
const ADVANCED_KEY_SET = new Set(ADVANCED_GROUPS.flatMap((g) => g.keys));

const MODEL_DEFAULTS = {
  mistral5: {
    temperature: '0.6',
    'top-p': '1',
    'top-k': '0',
    'min-p': '0.005',
    'model-id': 'mistral-5-nano',
    chunk: '16384',
  },
  qwen4exp: {
    'model-id': 'qwen3.8-flash-next',
  },
  qwen4moe: {
    'model-id': 'qwen4-35b-a3b',
  },
};

function effectiveDefault(option, arch) {
  const overrides = arch && MODEL_DEFAULTS[arch];
  if (overrides && Object.hasOwn(overrides, option.name)) return overrides[option.name];
  return option.default;
}

function defaultPlaceholder(option, arch) {
  const def = effectiveDefault(option, arch);
  if (option.name === 'lora') return 'off (no adapter)';
  if (option.name === 'api-key') return 'off (no authentication)';
  if (option.name === 'uncensor-spec') return 'builtin';
  if (arch === 'mistral5' && option.name === 'weights') return '<models-dir>/weights.faf';
  if (arch === 'mistral5' && option.name === 'ngram') return '';
  return def || '';
}

function helpTextFor(option, arch) {
  if (option.name === 'lora') {
    return 'Select a local LoRA adapter folder (containing adapter_config.json and adapter_model.safetensors) to customize model behavior on top of the base weights. Leave off to run the unmodified base model.';
  }
  if (option.name === 'lora-scale') {
    return 'Controls how strongly the LoRA adapter changes responses. 1 uses the adapter’s normal strength; 0 turns its effect completely off while still checking that the files load. Ignored when no LoRA adapter is selected.';
  }
  if (option.name === 'weights' && arch === 'mistral5') {
    return 'Path to the converted weights (.faf) file for this model profile.';
  }
  if (option.name === 'ngram' && arch === 'mistral5') {
    return 'Path to an n-gram lookup table file (not used by this model architecture).';
  }
  return option.help || '';
}

function choiceLabel(option, choice, arch) {
  const custom = OPTION_META[option.name]?.choicesLabel?.[choice];
  if (option.name === 'literal-tags' && choice === 'auto') {
    if (arch === 'qwen4moe') return 'auto (currently off)';
    if (arch === 'qwen4exp') return 'auto (currently on)';
    return 'auto (model default)';
  }
  return custom || choice;
}

function matchesDefault(option, value, def) {
  if (value == null) return true;
  if (def == null || def === '') return false;
  if (value === def) return true;
  if (isNumber(option)) {
    const a = Number(value);
    const b = Number(def);
    if (Number.isFinite(a) && Number.isFinite(b) && String(value).trim() !== '') return a === b;
  }
  return false;
}

function parentPromptCacheDir(weightsPath) {
  if (!weightsPath || typeof weightsPath !== 'string') return undefined;
  const clean = weightsPath.replace(/\/+$/, '');
  const i = clean.lastIndexOf('/');
  if (i <= 0) return undefined;
  const weightsDir = clean.slice(0, i);
  const j = weightsDir.lastIndexOf('/');
  if (j < 0) return undefined;
  const parent = j === 0 ? '' : weightsDir.slice(0, j);
  return `${parent}/prompt-cache`;
}

function splitTopLevel(text) {
  const parts = [];
  let depth = 0;
  let inQuote = false;
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuote) {
      if (ch === '"' && text[i - 1] !== '\\') inQuote = false;
      continue;
    }
    if (ch === '"') {
      inQuote = true;
    } else if (ch === '(') {
      depth++;
    } else if (ch === ')' && depth > 0) {
      depth--;
    } else if (depth === 0) {
      for (const sep of [', or ', '; ', ', ', ' or ']) {
        if (text.startsWith(sep, i)) {
          parts.push(text.slice(start, i).trim());
          i += sep.length - 1;
          start = i + 1;
          break;
        }
      }
    }
  }
  const tail = text.slice(start).trim();
  if (tail) parts.push(tail);
  return parts;
}

function parseHelpChoices(help, choices) {
  if (!help) return null;
  const colons = [];
  let depth = 0;
  let inQuote = false;
  for (let i = 0; i < help.length - 1; i++) {
    const ch = help[i];
    if (inQuote) {
      if (ch === '"' && help[i - 1] !== '\\') inQuote = false;
      continue;
    }
    if (ch === '"') inQuote = true;
    else if (ch === '(') depth++;
    else if (ch === ')' && depth > 0) depth--;
    else if (depth === 0 && ch === ':' && help[i + 1] === ' ') colons.push(i);
  }
  if (!colons.length) return null;

  const sortedChoices = choices?.length ? [...choices].sort((a, b) => b.length - a.length) : [];
  let splitAt = -1;
  for (const idx of colons) {
    const tail = help.slice(idx + 2).trimStart();
    if (sortedChoices.some((c) => tail.startsWith(c)) || tail.startsWith("'")) {
      splitAt = idx;
      break;
    }
  }
  if (splitAt < 0) splitAt = colons.at(-1);

  const intro = help.slice(0, splitAt).trim();
  const tail = help.slice(splitAt + 2).trim();
  const parts = splitTopLevel(tail);
  if (parts.length < 2) return null;

  const items = [];
  for (const part of parts) {
    if (sortedChoices.length) {
      const matched = sortedChoices.find((c) => {
        if (!part.startsWith(c)) return false;
        const next = part[c.length];
        return next == null || next === ' ' || next === '(' || next === '=';
      });
      if (!matched) return null;
      const rest = part.slice(matched.length).trim();
      let desc = '';
      if (rest.startsWith('(') && rest.endsWith(')')) desc = rest.slice(1, -1).trim();
      else if (rest.startsWith('=')) desc = rest.slice(1).trim();
      else if (rest) return null;
      if (/^both\b/i.test(desc)) return null;
      items.push({ name: matched, desc });
    } else {
      const m = part.match(/^('[^']+'[^()]*?)\s*\((.*)\)$/);
      if (!m) return null;
      items.push({ name: m[1].trim(), desc: m[2].trim() });
    }
  }

  if (items.length < 2 || (!items.some((i) => i.desc) && items.length < 3)) return null;
  if (choices?.length) items.sort((a, b) => choices.indexOf(a.name) - choices.indexOf(b.name));
  return { intro, items };
}

function OptionHelp({ option, arch }) {
  const def = effectiveDefault(option, arch);
  const rawText = helpTextFor(option, arch);
  const parsed = option.name === 'lora' || option.name === 'lora-scale' || (arch === 'mistral5' && (option.name === 'weights' || option.name === 'ngram'))
    ? null
    : parseHelpChoices(rawText, option.choices);
  if (!parsed) {
    const blocks = rawText
      .split(/\n+/)
      .flatMap((line) => (line.length > 140 ? line.split(/(?<=\.)\s+(?=[A-Z])/) : [line]))
      .map((s) => s.trim())
      .filter(Boolean);
    if (blocks.length <= 1) return rawText;
    return (
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: 0.75, lineHeight: 1.45 }}>
        {blocks.map((block, i) => (
          <Box key={i}>{block}</Box>
        ))}
      </Box>
    );
  }
  return (
    <>
      <Box>{parsed.intro}:</Box>
      <Box component="ul" sx={{ m: '8px 0 0', p: 0, listStyle: 'none', display: 'flex', flexDirection: 'column', gap: 0.75 }}>
        {parsed.items.map((item) => (
          <Box component="li" key={item.name} sx={{ lineHeight: 1.4 }}>
            <Box
              component="span"
              sx={{
                fontFamily: mono,
                fontWeight: 700,
                color: item.name === def ? 'md.primary' : 'md.onSurface',
              }}
            >
              {item.name}
            </Box>
            {item.desc && `: ${item.desc}`}
          </Box>
        ))}
      </Box>
    </>
  );
}

// Early feedback only; the engine's own checker decides on save.
function problem(option, value, ctx = {}) {
  if (value == null) return null;
  if (/[#\n]/.test(value)) return 'Values cannot contain # or line breaks.';
  const trimmed = value.trim();
  if ((option.kind === 'path' || option.kind === 'path_or_off') && trimmed !== '') {
    const allowedSentinel =
      (option.kind === 'path_or_off' && trimmed === 'off') || (option.name === 'vision' && trimmed === 'on');
    if (!allowedSentinel && !trimmed.startsWith('/') && !trimmed.startsWith('~/')) {
      return option.kind === 'path_or_off'
        ? option.name === 'vision'
          ? 'Path must start with / or ~/ (or be off / legacy on).'
          : 'Path must start with / or ~/ (or be off).'
        : 'Path must start with / or ~/.';
    }
  }
  if (!isNumber(option)) {
    if (value !== '' && trimmed === '') return 'Value cannot be blank.';
    return null;
  }
  const n = Number(value);
  if (!trimmed || !Number.isFinite(n)) return 'Enter a number.';
  if (option.kind === 'int' && !Number.isInteger(n)) return 'Enter a whole number.';
  if ((option.lo != null && n < option.lo) || (option.hi != null && n > option.hi)) return `Out of range ${range(option)}.`;
  if (option.name === 'slot-capacity' && ctx.totalCapacity > 0 && n > ctx.totalCapacity) {
    return `Must be ≤ total shared capacity (${count(ctx.totalCapacity)} tokens).`;
  }
  return null;
}

function inactiveReason(optionName, eff) {
  const vis = (eff.vision ?? 'off').trim();
  if (optionName === 'vision-preprocess-limit' && (!vis || vis === 'off')) {
    return 'Set a vision tower path to enable image decoding limits.';
  }
  const lora = (eff.lora ?? 'off').trim();
  if (optionName === 'lora-scale' && (!lora || lora === 'off')) {
    return 'Select a LoRA adapter to adjust strength.';
  }
  const pc = eff['prompt-cache'] ?? 'on';
  if (
    ['prompt-cache-dir', 'prompt-cache-gib', 'prompt-cache-idle-s', 'prompt-cache-write-gib-per-hour', 'prompt-cache-disk-free-gib'].includes(optionName) &&
    pc !== 'on'
  ) {
    return pc === 'ram' ? 'Not used in RAM-only prompt cache mode.' : 'Prompt cache is disabled.';
  }
  if (optionName === 'ngram-cache-rows' && eff['ngram-in-ram'] === 'on') {
    return 'Ignored while the full n-gram table is pinned in RAM.';
  }
  const cap = Number(eff['thinking-cap'] ?? 0);
  if (optionName === 'thinking-cap-grace' && (!Number.isFinite(cap) || cap <= 0)) {
    return 'Set a thinking cap above 0 to enable grace tokens.';
  }
  const mtpOn = (eff.mtp ?? 'on') !== 'off';
  if (optionName.startsWith('mtp-') && optionName !== 'mtp' && !mtpOn) {
    return 'Disabled while MTP drafting is off.';
  }
  if (optionName === 'draft-head-2stage' && !mtpOn) {
    return 'Disabled while MTP drafting is off.';
  }
  if (optionName === 'mtp-margin-slope' && eff['mtp-escalating-margin'] === 'off') {
    return 'Disabled while escalating margin is off.';
  }
  if ((optionName === 'suffix-draft-max' || optionName === 'suffix-min-match') && eff['suffix-draft'] === 'off') {
    return 'Disabled while suffix drafting is off.';
  }
  return null;
}

function Option({
  id,
  option,
  value,
  changed,
  paths,
  arch,
  disabledReason,
  warning,
  validationCtx,
  isAdvancedBadge,
  resetKey,
  onChange,
  onBrowseLora,
}) {
  const [reveal, setReveal] = useState(false);
  const [selectOpen, setSelectOpen] = useState(false);
  const [cleared, setCleared] = useState(false);
  useEffect(() => {
    setCleared(false);
  }, [resetKey]);
  const meta = OPTION_META[option.name] || {};
  const def = effectiveDefault(option, arch);
  const defDisplay = defaultPlaceholder(option, arch);
  const unset = value == null;
  const isDefault = matchesDefault(option, value, def);
  const wide = Boolean(meta.wide) || option.kind === 'path' || option.kind === 'path_or_off';
  const isDisabled = Boolean(disabledReason);
  const error = problem(option, value, validationCtx);
  const mark = changed ? (unset ? 'resets to default' : 'changed') : null;
  const limits = isNumber(option) && range(option);
  const isOffSentinel = (option.name === 'lora' || option.name === 'api-key') && (value === 'off' || value == null || value === '');

  const showReset =
    (!unset && !isDefault) ||
    (cleared && !option.secret && (!wide || option.name === 'lora-scale' || option.name === 'prompt-cache-idle-s') && def != null && def !== '');

  const header = (
    <Box sx={{ display: 'flex', alignItems: 'flex-start', gap: 0.75, mb: 0.75, minHeight: 24, flex: 1 }}>
      <Box sx={{ flex: 1, minWidth: 0 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 0.75 }}>
          <Typography
            component="label"
            htmlFor={id}
            variant="body2"
            sx={{
              fontWeight: 600,
              lineHeight: 1.3,
              color: error ? 'error.main' : changed ? 'md.primary' : isDisabled ? 'md.onSurfaceVariant' : 'md.onSurface',
              cursor: option.kind === 'onoff' ? 'pointer' : 'default',
            }}
          >
            {meta.label || option.name}
          </Typography>
          <Typography
            component="span"
            variant="caption"
            sx={{
              fontFamily: mono,
              fontSize: '0.7rem',
              lineHeight: 1.2,
              color: 'md.onSurfaceVariant',
              opacity: isDisabled ? 0.7 : 0.85,
              overflowWrap: 'anywhere',
            }}
          >
            {option.name}
          </Typography>
          {isAdvancedBadge && (
            <Chip
              size="small"
              variant="outlined"
              label="Advanced"
              sx={{ height: 18, fontSize: '0.65rem', '& .MuiChip-label': { px: 0.75 } }}
            />
          )}
          {mark && (
            <Chip
              size="small"
              color={error ? 'error' : 'primary'}
              variant="outlined"
              label={mark}
              sx={{ height: 18, fontSize: '0.65rem', fontWeight: 600, '& .MuiChip-label': { px: 0.75 } }}
            />
          )}
        </Box>
        {(disabledReason || meta.desc) && (
          <Typography
            variant="caption"
            color={disabledReason ? 'md.onSurfaceVariant' : 'text.secondary'}
            sx={{
              display: 'block',
              mt: 0.25,
              lineHeight: 1.35,
              fontStyle: disabledReason ? 'italic' : 'normal',
            }}
          >
            {disabledReason || meta.desc}
          </Typography>
        )}
      </Box>
      <Box sx={{ display: 'flex', alignItems: 'center', flexShrink: 0, mt: -0.25, mr: -0.5 }}>
        {showReset && (
          <IconButton
            size="small"
            aria-label={`Reset ${option.name} to default`}
            title="Reset to default"
            onClick={() => {
              setCleared(false);
              onChange(null);
            }}
            sx={{ width: 28, height: 28 }}
          >
            <UndoRounded sx={{ fontSize: 17 }} />
          </IconButton>
        )}
        <Info label={`About ${option.name}`}>
          <OptionHelp option={option} arch={arch} />
          {!(arch === 'mistral5' && option.name === 'ngram') && (
            <Box sx={{ mt: 1, fontWeight: 600, overflowWrap: 'anywhere' }}>
              Default {arch === 'mistral5' && option.name === 'weights' ? '<models-dir>/weights.faf' : (def || 'empty')}
              {limits && `, range ${limits}`}
            </Box>
          )}
        </Info>
      </Box>
    </Box>
  );

  const warningLine = warning && !error && (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, mt: 0.5, color: 'warning.main' }}>
      <WarningAmberRounded sx={{ fontSize: 15, flexShrink: 0 }} />
      <Typography variant="caption" sx={{ lineHeight: 1.3 }}>
        {warning}
      </Typography>
    </Box>
  );

  const wrapSx = {
    gridColumn: wide ? '1 / -1' : 'auto',
    display: 'flex',
    flexDirection: 'column',
    height: '100%',
    minWidth: 0,
    opacity: isDisabled ? 0.62 : 1,
    transition: 'opacity 140ms ease',
  };

  if (option.kind === 'onoff') {
    const checked = (value ?? def) === 'on';
    return (
      <Box sx={wrapSx}>
        {header}
        <Box
          sx={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            minHeight: 40,
            height: 40,
            pl: 1.5,
            pr: 0.75,
            borderRadius: '10px',
            border: 1,
            borderColor: changed ? 'md.primary' : 'md.outlineVariant',
            boxShadow: changed ? (t) => `inset 0 0 0 1px ${t.vars.palette.md.primary}` : 'none',
            bgcolor: (t) => `color-mix(in srgb, ${t.vars.palette.md.surfaceContainerLowest} 50%, transparent)`,
            cursor: isDisabled ? 'not-allowed' : 'default',
            '&:hover': !isDisabled ? { borderColor: changed ? 'md.primary' : 'md.outline' } : undefined,
          }}
        >
          <Typography
            component="span"
            variant="body2"
            sx={{
              fontFamily: mono,
              fontSize: '0.8125rem',
              color: unset ? 'md.onSurfaceVariant' : 'md.onSurface',
            }}
          >
            {checked ? 'on' : 'off'}
            {unset ? ' (default)' : ''}
          </Typography>
          <Switch
            checked={checked}
            disabled={isDisabled}
            onChange={(e) => onChange(e.target.checked ? 'on' : 'off')}
            slotProps={{ input: { id, role: 'switch', 'aria-label': meta.label || option.name } }}
          />
        </Box>
        {warningLine}
      </Box>
    );
  }

  if (option.name === 'prompt-cache-idle-s') {
    const rawVal = cleared && value == null ? '' : (value ?? def ?? '0');
    const parsedNum = rawVal.trim() === '' ? Number.NaN : Number(rawVal);
    const hasValidNum = Number.isFinite(parsedNum);
    const stops = [0, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 14400, 18000, 21600];
    const sliderMaxSec = stops[stops.length - 1];
    const formatIdle = (sec) => {
      if (sec <= 0) return 'evict';
      if (sec % 3600 === 0) return `${sec / 3600}h`;
      if (sec % 60 === 0) return `${sec / 60}m`;
      return `${sec}s`;
    };
    const nearestIdx = (sec) => {
      if (sec <= 0) return 0;
      if (sec >= sliderMaxSec) return stops.length - 1;
      let best = 0;
      let bestDiff = Math.abs(stops[0] - sec);
      for (let i = 1; i < stops.length; i++) {
        const d = Math.abs(stops[i] - sec);
        if (d < bestDiff) {
          bestDiff = d;
          best = i;
        }
      }
      return best;
    };
    const sliderIdx = hasValidNum ? nearestIdx(parsedNum) : 0;
    const marks = stops.map((_, i) => ({ value: i }));
    const showOverflow = hasValidNum && parsedNum > sliderMaxSec && !error;
    const captionId = error || showOverflow ? `${id}-caption` : undefined;
    return (
      <Box sx={wrapSx}>
        {header}
        <Box
          sx={{
            display: 'flex',
            alignItems: 'center',
            height: 40,
            minHeight: 40,
            borderRadius: '10px',
            border: 1,
            borderColor: error ? 'error.main' : changed ? 'md.primary' : 'md.outlineVariant',
            boxShadow: changed
              ? (t) => `inset 0 0 0 1px ${error ? t.vars.palette.error.main : t.vars.palette.md.primary}`
              : 'none',
            bgcolor: (t) => `color-mix(in srgb, ${t.vars.palette.md.surfaceContainerLowest} 50%, transparent)`,
            cursor: isDisabled ? 'not-allowed' : 'default',
            '&:hover': !isDisabled ? { borderColor: error ? 'error.main' : changed ? 'md.primary' : 'md.outline' } : undefined,
            '&:has(input[type="text"]:focus-visible)': {
              borderColor: error ? 'error.main' : 'md.primary',
              boxShadow: (t) => `inset 0 0 0 1px ${error ? t.vars.palette.error.main : t.vars.palette.md.primary}`,
            },
          }}
        >
          <Box sx={{ flex: 1, minWidth: 0, display: 'flex', alignItems: 'center', gap: 1.5, px: 1.75, height: '100%' }}>
            <Typography variant="caption" color="md.onSurfaceVariant" sx={{ fontSize: '0.75rem', whiteSpace: 'nowrap', flexShrink: 0 }}>
              evict
            </Typography>
            <Slider
              size="small"
              disabled={isDisabled}
              min={0}
              max={stops.length - 1}
              step={1}
              marks={marks}
              value={sliderIdx}
              valueLabelDisplay="auto"
              valueLabelFormat={(idx) => formatIdle(stops[idx] ?? 0)}
              getAriaValueText={(idx) => formatIdle(stops[idx] ?? 0)}
              aria-label={meta.label || option.name}
              onChange={(_, next) => {
                const idx = Array.isArray(next) ? next[0] : next;
                setCleared(false);
                onChange(String(stops[idx] ?? 0));
              }}
              sx={{
                flex: 1,
                minWidth: { xs: 60, sm: 100 },
                height: 2,
                my: 0,
                py: '14px',
                '@media (pointer: coarse)': { py: '17px' },
              }}
            />
            <Typography variant="caption" color="md.onSurfaceVariant" sx={{ fontSize: '0.75rem', whiteSpace: 'nowrap', flexShrink: 0 }}>
              6h
            </Typography>
          </Box>
          <Divider orientation="vertical" flexItem sx={{ borderColor: 'md.outlineVariant' }} />
          <Box sx={{ width: { xs: 84, sm: 108 }, flexShrink: 0, display: 'flex', alignItems: 'center', height: '100%', pr: 1.5 }}>
            <Box
              component="input"
              id={id}
              type="text"
              inputMode="decimal"
              spellCheck={false}
              disabled={isDisabled}
              aria-label={`${meta.label || option.name} value`}
              aria-invalid={Boolean(error)}
              aria-describedby={captionId}
              value={rawVal}
              placeholder={def ?? '0'}
              onChange={(e) => {
                setCleared(e.target.value === '');
                onChange(e.target.value);
              }}
              sx={{
                width: '100%',
                minWidth: 0,
                border: 0,
                outline: 0,
                bgcolor: 'transparent',
                color: isDisabled ? 'text.disabled' : 'text.primary',
                fontFamily: 'inherit',
                fontSize: '0.875rem',
                fontVariantNumeric: 'tabular-nums',
                textAlign: 'right',
                pl: 1,
                pr: 0.75,
                '&::placeholder': { color: 'md.onSurfaceVariant', opacity: 0.85 },
              }}
            />
            <Typography variant="caption" color="md.onSurfaceVariant" sx={{ fontSize: '0.78rem', lineHeight: 1.4, flexShrink: 0 }}>
              s
            </Typography>
          </Box>
        </Box>
        {error && (
          <Typography id={captionId} variant="caption" color="error.main" sx={{ mt: 0.5, mx: 1.5 }}>
            {error}
          </Typography>
        )}
        {showOverflow && (
          <Typography id={captionId} variant="caption" color="md.onSurfaceVariant" sx={{ mt: 0.5, mx: 1.5 }}>
            Slider tops out at 6h (21600s); typed value {rawVal}s will be saved.
          </Typography>
        )}
        {warningLine}
      </Box>
    );
  }

  if (option.name === 'lora-scale') {
    const rawVal = cleared && value == null ? '' : (value ?? def ?? '1');
    const parsedNum = rawVal.trim() === '' ? Number.NaN : Number(rawVal);
    const hasValidNum = Number.isFinite(parsedNum);
    const sliderMax = 2;
    const sliderVal = hasValidNum ? Math.min(sliderMax, Math.max(0, parsedNum)) : 1;
    const marks = [0, 0.5, 1, 1.5, 2].map((v) => ({ value: v }));
    const showOverflow = hasValidNum && parsedNum > sliderMax && !error;
    const captionId = error || showOverflow ? `${id}-caption` : undefined;
    return (
      <Box sx={wrapSx}>
        {header}
        <Box
          sx={{
            display: 'flex',
            alignItems: 'center',
            height: 40,
            minHeight: 40,
            borderRadius: '10px',
            border: 1,
            borderColor: error ? 'error.main' : changed ? 'md.primary' : 'md.outlineVariant',
            boxShadow: changed
              ? (t) => `inset 0 0 0 1px ${error ? t.vars.palette.error.main : t.vars.palette.md.primary}`
              : 'none',
            bgcolor: (t) => `color-mix(in srgb, ${t.vars.palette.md.surfaceContainerLowest} 50%, transparent)`,
            cursor: isDisabled ? 'not-allowed' : 'default',
            '&:hover': !isDisabled ? { borderColor: error ? 'error.main' : changed ? 'md.primary' : 'md.outline' } : undefined,
            '&:has(input[type="text"]:focus-visible)': {
              borderColor: error ? 'error.main' : 'md.primary',
              boxShadow: (t) => `inset 0 0 0 1px ${error ? t.vars.palette.error.main : t.vars.palette.md.primary}`,
            },
          }}
        >
          <Box sx={{ flex: 1, minWidth: 0, display: 'flex', alignItems: 'center', gap: 1.5, px: 1.75, height: '100%' }}>
            <Typography variant="caption" color="md.onSurfaceVariant" sx={{ fontSize: '0.75rem', whiteSpace: 'nowrap', flexShrink: 0 }}>
              0×
            </Typography>
            <Slider
              size="small"
              disabled={isDisabled}
              min={0}
              max={sliderMax}
              step={0.05}
              marks={marks}
              value={sliderVal}
              valueLabelDisplay="auto"
              valueLabelFormat={(v) => `${Number(v.toFixed(2))}×`}
              aria-label={meta.label || option.name}
              onChange={(_, next) => {
                const n = Array.isArray(next) ? next[0] : next;
                const formatted = Number(n.toFixed(2)).toString();
                setCleared(false);
                onChange(formatted);
              }}
              sx={{
                flex: 1,
                minWidth: { xs: 60, sm: 100 },
                height: 2,
                my: 0,
                py: '14px',
                '@media (pointer: coarse)': { py: '17px' },
              }}
            />
            <Typography variant="caption" color="md.onSurfaceVariant" sx={{ fontSize: '0.75rem', whiteSpace: 'nowrap', flexShrink: 0 }}>
              2×
            </Typography>
          </Box>
          <Divider orientation="vertical" flexItem sx={{ borderColor: 'md.outlineVariant' }} />
          <Box sx={{ width: { xs: 76, sm: 92 }, flexShrink: 0, display: 'flex', alignItems: 'center', height: '100%', pr: 1.5 }}>
            <Box
              component="input"
              id={id}
              type="text"
              inputMode="decimal"
              spellCheck={false}
              disabled={isDisabled}
              aria-label={`${meta.label || option.name} value`}
              aria-invalid={Boolean(error)}
              aria-describedby={captionId}
              value={rawVal}
              placeholder={def ?? '1'}
              onChange={(e) => {
                setCleared(e.target.value === '');
                onChange(e.target.value);
              }}
              sx={{
                width: '100%',
                minWidth: 0,
                border: 0,
                outline: 0,
                bgcolor: 'transparent',
                color: isDisabled ? 'text.disabled' : 'text.primary',
                fontFamily: 'inherit',
                fontSize: '0.875rem',
                fontVariantNumeric: 'tabular-nums',
                textAlign: 'right',
                pl: 1,
                pr: 0.75,
                '&::placeholder': { color: 'md.onSurfaceVariant', opacity: 0.85 },
              }}
            />
            <Typography variant="caption" color="md.onSurfaceVariant" sx={{ fontSize: '0.78rem', lineHeight: 1.4, flexShrink: 0 }}>
              ×
            </Typography>
          </Box>
        </Box>
        {error && (
          <Typography id={captionId} variant="caption" color="error.main" sx={{ mt: 0.5, mx: 1.5 }}>
            {error}
          </Typography>
        )}
        {showOverflow && (
          <Typography id={captionId} variant="caption" color="md.onSurfaceVariant" sx={{ mt: 0.5, mx: 1.5 }}>
            Slider tops out at {sliderMax}×; typed value {rawVal}× will be saved (allowed range 0–8×).
          </Typography>
        )}
        {warningLine}
      </Box>
    );
  }

  if (option.name === 'mtp-vocab-filter') {
    const selected = parseVocabFilter(value ?? def);
    const allSelected = selected.includes('all');
    return (
      <Box sx={wrapSx}>
        {header}
        <TextField
          select
          id={id}
          fullWidth
          disabled={isDisabled}
          value={selected}
          onChange={(e) => onChange(nextVocabFilter(selected, e.target.value))}
          sx={{
            '& .MuiSelect-select': {
              pr: '32px !important',
              py: '8.5px',
              minHeight: 'unset',
              fontFamily: mono,
              fontSize: '0.8125rem',
              color: unset ? 'md.onSurfaceVariant' : 'inherit',
            },
            ...(changed && {
              '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
            }),
          }}
          slotProps={{
            select: {
              multiple: true,
              open: selectOpen,
              onOpen: () => setSelectOpen(true),
              onClose: () => setSelectOpen(false),
              IconComponent: ArrowDropDownRounded,
              renderValue: (vals) => {
                const text = vals.join('+');
                return unset ? `${text} (default)` : text;
              },
            },
            input: { sx: { minHeight: 40 } },
          }}
        >
          <MenuItem value="all" dense>
            <Checkbox size="small" checked={allSelected} sx={{ p: 0.5, mr: 1 }} />
            <Typography variant="body2" sx={{ fontFamily: mono, fontWeight: 600, mr: 1 }}>all</Typography>
            <Typography variant="caption" color="md.onSurfaceVariant">Full vocab</Typography>
          </MenuItem>
          <Divider sx={{ my: 0.5 }} />
          {VOCAB_BLOCKS.map((b) => (
            <MenuItem key={b.id} value={b.id} dense>
              <Checkbox
                size="small"
                checked={!allSelected && selected.includes(b.id)}
                disabled={!allSelected && b.id === 'en'}
                sx={{ p: 0.5, mr: 1 }}
              />
              <Typography variant="body2" sx={{ fontFamily: mono, fontWeight: 600, minWidth: 52 }}>{b.id}</Typography>
              <Typography variant="caption" color="md.onSurfaceVariant">{b.label}</Typography>
            </MenuItem>
          ))}
        </TextField>
        {warningLine}
      </Box>
    );
  }

  if (option.choices?.length > 0) {
    const choices = value != null && !option.choices.includes(value) ? [...option.choices, value] : option.choices;
    return (
      <Box sx={wrapSx}>
        {header}
        <TextField
          select
          id={id}
          fullWidth
          disabled={isDisabled}
          value={value ?? def}
          onChange={(e) => onChange(e.target.value)}
          sx={{
            '& .MuiSelect-select': {
              pr: '32px !important',
              py: '8.5px',
              minHeight: 'unset',
              fontSize: '0.875rem',
              color: unset ? 'md.onSurfaceVariant' : 'inherit',
            },
            ...(changed && {
              '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
            }),
          }}
          slotProps={{
            select: {
              open: selectOpen,
              onOpen: () => setSelectOpen(true),
              onClose: () => setSelectOpen(false),
              IconComponent: ArrowDropDownRounded,
            },
            input: { sx: { minHeight: 40 } },
          }}
        >
          {choices.map((c) => (
            <MenuItem key={c} value={c}>
              {choiceLabel(option, c, arch)}
              {c === def ? ' (default)' : ''}
            </MenuItem>
          ))}
        </TextField>
        {warningLine}
      </Box>
    );
  }

  const isPathOption = option.kind === 'path' || option.kind === 'path_or_off';
  const pathOptions = isPathOption ? (paths?.[option.name] ?? []).filter((p) => !(option.name === 'lora' && p === 'off')) : [];
  if (isPathOption && pathOptions.length > 0) {
    const displayedPath = option.name === 'lora' && isOffSentinel ? '' : (value ?? '');
    return (
      <Box sx={wrapSx}>
        {header}
        <Autocomplete
          id={id}
          freeSolo
          disableClearable
          disabled={isDisabled}
          openOnFocus
          options={pathOptions}
          value={displayedPath}
          inputValue={displayedPath}
          open={selectOpen}
          onOpen={() => setSelectOpen(true)}
          onClose={() => setSelectOpen(false)}
          onChange={(_, next) => onChange(next ?? '')}
          onInputChange={(_, next, reason) => {
            if (reason === 'input') onChange(next);
          }}
          filterOptions={(opts, state) => {
            const q = state.inputValue.trim().toLowerCase();
            if (!q || state.inputValue === displayedPath) return opts;
            return opts.filter((o) => o.toLowerCase().includes(q));
          }}
          renderOption={(props, opt) => (
            <Box component="li" {...props} key={opt} sx={{ fontFamily: mono, fontSize: '0.8125rem' }}>
              {opt}
            </Box>
          )}
          sx={{
            '& .MuiOutlinedInput-root.MuiAutocomplete-inputRoot': { py: 0, pl: 0, pr: '6px !important', minHeight: 40 },
            '& .MuiOutlinedInput-root.MuiAutocomplete-inputRoot .MuiAutocomplete-input': { py: '8.5px', px: '14px' },
            ...(changed && !error && {
              '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
            }),
          }}
          renderInput={(params) => (
            <TextField
              {...params}
              fullWidth
              placeholder={defDisplay}
              error={Boolean(error)}
              helperText={error || undefined}
              autoComplete="off"
              slotProps={{
                htmlInput: {
                  ...params.slotProps?.htmlInput,
                  spellCheck: false,
                  'aria-label': meta.label || option.name,
                  style: { fontFamily: mono, fontSize: '0.8125rem' },
                },
                input: {
                  ...params.slotProps?.input,
                  endAdornment: (
                    <InputAdornment position="end" sx={{ ml: 0.5 }}>
                      <IconButton
                        size="small"
                        disabled={isDisabled}
                        aria-label={`Open ${option.name} paths`}
                        tabIndex={-1}
                        onMouseDown={(e) => {
                          e.preventDefault();
                          setSelectOpen((v) => !v);
                        }}
                        sx={{ width: 28, height: 28 }}
                      >
                        <ArrowDropDownRounded
                          sx={{ fontSize: 20, transform: selectOpen ? 'rotate(180deg)' : 'none', transition: 'transform 150ms' }}
                        />
                      </IconButton>
                      {option.name === 'lora' && onBrowseLora && (
                        <Button
                          size="small"
                          variant="tonal"
                          onMouseDown={(e) => e.stopPropagation()}
                          onClick={onBrowseLora}
                          sx={{ ml: 0.5, px: 1.5, minHeight: 28, height: 28, whiteSpace: 'nowrap', flexShrink: 0 }}
                        >
                          Browse
                        </Button>
                      )}
                    </InputAdornment>
                  ),
                },
              }}
            />
          )}
        />
        {warningLine}
      </Box>
    );
  }

  const editableDefault = !option.secret && !isPathOption && option.name !== 'api-key' && option.name !== 'uncensor-spec' && def != null && def !== '';
  const displayedValue =
    option.name === 'lora' && isOffSentinel
      ? ''
      : option.name === 'api-key' && isOffSentinel
        ? ''
        : option.name === 'uncensor-spec' && (value == null || value === '' || value === 'builtin')
          ? ''
          : cleared && value == null
            ? ''
            : (value ?? (editableDefault ? def : ''));
  const maskPassword = option.secret && !reveal && !(option.name === 'api-key' && isOffSentinel);

  return (
    <Box sx={wrapSx}>
      {header}
      <TextField
        id={id}
        fullWidth
        disabled={isDisabled}
        type={maskPassword ? 'password' : 'text'}
        value={displayedValue}
        placeholder={editableDefault ? (cleared ? def : undefined) : defDisplay}
        onChange={(e) => {
          setCleared(e.target.value === '');
          onChange(e.target.value);
        }}
        error={Boolean(error)}
        helperText={error || undefined}
        autoComplete={option.secret ? 'new-password' : 'off'}
        sx={{
          ...(wide && { '& input:not(:focus)': { textOverflow: 'ellipsis' } }),
          ...(changed && !error && {
            '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
          }),
        }}
        slotProps={{
          htmlInput: {
            spellCheck: false,
            'aria-label': meta.label || option.name,
            inputMode: !isNumber(option) || option.lo < 0 ? 'text' : option.kind === 'int' ? 'numeric' : 'decimal',
            style: wide
              ? { fontFamily: mono, fontSize: '0.8125rem' }
              : { fontVariantNumeric: 'tabular-nums', fontSize: '0.875rem' },
          },
          input: {
            sx: { minHeight: 40, pr: option.secret || option.name === 'lora' ? 1 : 1.75 },
            endAdornment:
              meta.unit || (option.secret && !isOffSentinel) || (option.name === 'lora' && onBrowseLora) ? (
                <InputAdornment position="end" sx={{ ml: 0.5, gap: 0.5, flexShrink: 0 }}>
                  {meta.unit && (
                    <Typography variant="caption" color="md.onSurfaceVariant" sx={{ fontSize: '0.78rem', lineHeight: 1.4, whiteSpace: 'nowrap', pr: 0.25 }}>
                      {meta.unit}
                    </Typography>
                  )}
                  {option.secret && !isOffSentinel && (
                    <IconButton
                      size="small"
                      aria-label={reveal ? 'Hide value' : 'Show value'}
                      onClick={() => setReveal(!reveal)}
                      sx={{ width: 28, height: 28 }}
                    >
                      {reveal ? <VisibilityOffRounded sx={{ fontSize: 18 }} /> : <VisibilityRounded sx={{ fontSize: 18 }} />}
                    </IconButton>
                  )}
                  {option.name === 'lora' && onBrowseLora && (
                    <Button
                      size="small"
                      variant="tonal"
                      onClick={onBrowseLora}
                      sx={{ px: 1.5, minHeight: 28, height: 28, whiteSpace: 'nowrap', flexShrink: 0 }}
                    >
                      Browse
                    </Button>
                  )}
                </InputAdornment>
              ) : undefined,
          },
        }}
      />
      {warningLine}
    </Box>
  );
}

function buildSectionList(schema, arch, needle) {
  if (!schema) return { quickSections: [], advancedSections: [], advancedTotal: 0 };
  const byName = new Map();
  for (const g of schema.groups) {
    for (const o of g.options) {
      if (DEPRECATED_FLAGS.has(o.name)) continue;
      if (HIDDEN_BY_ARCH[arch]?.has(o.name)) continue;
      byName.set(o.name, o);
    }
  }

  const assigned = new Set();
  const buildFromDefs = (defs, isAdvanced) =>
    defs
      .map((def) => {
        const options = def.keys
          .map((k) => {
            const opt = byName.get(k);
            if (opt) assigned.add(k);
            return opt;
          })
          .filter(Boolean);
        return { ...def, isAdvanced, options };
      })
      .filter((s) => s.options.length > 0);

  const quickSections = buildFromDefs(QUICK_GROUPS, false);
  const advancedSections = buildFromDefs(ADVANCED_GROUPS, true);

  // Gracefully retain any future schema flag not yet categorized inside Server & Logging.
  const leftovers = [];
  for (const [name, opt] of byName) {
    if (!assigned.has(name) && !QUICK_KEY_SET.has(name) && !ADVANCED_KEY_SET.has(name)) {
      leftovers.push(opt);
    }
  }
  if (leftovers.length > 0) {
    const serverSection = advancedSections.find((s) => s.id === 'adv-server');
    if (serverSection) serverSection.options.push(...leftovers);
    else advancedSections.push({ id: 'adv-server', title: 'Server & Logging', subtitle: 'Additional engine settings.', isAdvanced: true, options: leftovers });
  }

  const advancedTotal = advancedSections.reduce((sum, s) => sum + s.options.length, 0);

  if (!needle) {
    return { quickSections, advancedSections, advancedTotal };
  }

  const matchOption = (opt) => {
    const meta = OPTION_META[opt.name] || {};
    const hay = [
      opt.name,
      meta.label || '',
      meta.desc || '',
      ...(meta.aliases || []),
      helpTextFor(opt, arch),
    ]
      .join(' ')
      .toLowerCase();
    return hay.includes(needle);
  };

  return {
    quickSections: quickSections
      .map((s) => ({ ...s, options: s.options.filter(matchOption) }))
      .filter((s) => s.options.length > 0),
    advancedSections: advancedSections
      .map((s) => ({ ...s, options: s.options.filter(matchOption) }))
      .filter((s) => s.options.length > 0),
    advancedTotal,
  };
}

function SectionCard({ section, name, changes, docValues, paths, activeArch, eff, validationCtx, showAdvancedBadge, resetKey, onEdit, onBrowseLora }) {
  const changedCount = section.options.filter((o) => o.name in changes).length;
  return (
    <Box
      component="section"
      aria-labelledby={`${name}-${section.id}`}
      sx={[
        cardSurface('neutral'),
        {
          borderRadius: '20px',
          p: { xs: 1.75, sm: 2.25 },
          display: 'grid',
          gap: 1.75,
        },
      ]}
    >
      <Box sx={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 1 }}>
        <Box sx={{ minWidth: 0 }}>
          <Box sx={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 0.75 }}>
            <Typography id={`${name}-${section.id}`} variant="subtitle1" component="h3" sx={{ fontWeight: 700, lineHeight: 1.25 }}>
              {section.title}
            </Typography>
            {section.isAdvanced && showAdvancedBadge && (
              <Chip size="small" variant="outlined" label="Advanced" sx={{ height: 20, fontSize: '0.68rem' }} />
            )}
            {changedCount > 0 && (
              <Chip
                size="small"
                color="primary"
                label={`${changedCount} changed`}
                sx={{ height: 20, fontSize: '0.68rem', fontWeight: 600 }}
              />
            )}
          </Box>
          {section.subtitle && (
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 0.25 }}>
              {section.subtitle}
            </Typography>
          )}
        </Box>
      </Box>

      <Box
        sx={{
          display: 'grid',
          gridTemplateColumns: { xs: 'minmax(0, 1fr)', md: 'repeat(2, minmax(0, 1fr))' },
          alignItems: 'stretch',
          columnGap: 2,
          rowGap: 2,
        }}
      >
        {section.options.map((option) => {
          const changed = option.name in changes;
          const val = changed ? changes[option.name] : docValues[option.name];
          const warn =
            option.name === 'prompt-cache-gib' &&
            (eff['prompt-cache'] ?? 'on') === 'on' &&
            Number(eff['prompt-cache-gib'] ?? option.default) === 0
              ? 'Warning: 0 GiB disables the prompt cache even though mode is set to "on".'
              : null;
          return (
            <Option
              key={option.name}
              id={`${name}--${option.name}`}
              option={option}
              changed={changed}
              paths={paths}
              arch={activeArch}
              value={val}
              disabledReason={inactiveReason(option.name, eff)}
              warning={warn}
              validationCtx={validationCtx}
              isAdvancedBadge={showAdvancedBadge && section.isAdvanced}
              resetKey={resetKey}
              onChange={(nextVal) => onEdit(option, nextVal)}
              onBrowseLora={
                option.name === 'lora'
                  ? () =>
                      onBrowseLora({
                        arch: activeArch,
                        profileName: name,
                        weightsPath: eff.weights || '',
                        modelId: eff['model-id'] || '',
                        currentValue: val,
                        apply: (picked) => onEdit(option, picked),
                      })
                  : undefined
              }
            />
          );
        })}
      </Box>
    </Box>
  );
}

function Editor({
  name,
  visible,
  profile,
  env,
  onOpenPermissions,
  toolbar,
  schema,
  schemaError,
  paths,
  query,
  setQuery,
  showAdvanced,
  setShowAdvanced,
  engine,
  offline,
  ask,
  notify,
  refresh,
  onAction,
  onDirty,
  onBrowseLora,
}) {
  const startProblem = profileProblem(profile, engine);
  const pathIssues = profile.path_issues;
  const [doc, setDoc] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [view, setView] = useState('form');
  const [changes, setChanges] = useState({});
  const [text, setText] = useState(null);
  const [saving, setSaving] = useState(false);
  const [switchingRam, setSwitchingRam] = useState(false);
  const [failure, setFailure] = useState(null);
  const [savedSince, setSavedSince] = useState(undefined);
  const [resetSeq, setResetSeq] = useState(0);

  // Without the checker there is no schema: show the file, read only.
  const mode = schemaError ? 'raw' : view;
  const edits = mode === 'form' ? Object.keys(changes).length : Number(text !== null && text !== doc?.text);
  const dirty = edits > 0;

  const activeWeights = doc ? ('weights' in changes ? changes.weights : doc.values.weights) : undefined;
  const activeModelId = doc ? ('model-id' in changes ? changes['model-id'] : doc.values['model-id']) : '';
  const savedArch = activeWeights === doc?.values?.weights ? profile?.arch : '';
  const detectedArch = (activeWeights && paths?.weights_arch?.[activeWeights]) || savedArch || '';
  const activeArch = (() => {
    const a = String(detectedArch).trim().toLowerCase();
    if (a && Object.hasOwn(MODEL_DEFAULTS, a)) return a;
    const hint = `${name || ''} ${activeWeights || ''} ${activeModelId || ''}`.toLowerCase();
    if (hint.includes('mistral5') || hint.includes('nemochonk')) return 'mistral5';
    if (hint.includes('qwen3.8') || hint.includes('qwen38') || hint.includes('flash-next') || hint.includes('qwen4exp')) return 'qwen4exp';
    if (hint.includes('qwen4') || hint.includes('qwen4moe') || hint.includes('35b-a3b')) return 'qwen4moe';
    return a;
  })();

  const flatOptions = schema ? schema.groups.flatMap((g) => g.options) : [];
  function effectiveValue(key) {
    if (!doc) return undefined;
    const raw = key in changes ? changes[key] : doc.values[key];
    if (raw != null) return raw;
    const opt = flatOptions.find((o) => o.name === key);
    return opt ? effectiveDefault(opt, activeArch) : undefined;
  }

  function permissionValue(key) {
    if (!doc) return undefined;
    const raw = key in changes ? changes[key] : doc.values[key];
    if (raw != null && String(raw).trim() !== '') return raw;
    if (key === 'prompt-cache-dir') {
      const w = 'weights' in changes ? changes.weights : doc.values.weights;
      const derived = parentPromptCacheDir(w);
      if (derived) return derived;
    }
    const opt = flatOptions.find((o) => o.name === key);
    return opt ? effectiveDefault(opt, activeArch) : undefined;
  }

  const weightsPath = permissionValue('weights');
  const cacheDir = permissionValue('prompt-cache-dir');
  const promptCache = permissionValue('prompt-cache');

  // The toolbar opens the same permission instructions as the editor banner.
  const report = useEffectEvent(() => onDirty(name, { dirty, weightsPath, cacheDir, promptCache }));
  useEffect(() => report(), [dirty, weightsPath, cacheDir, promptCache]);

  async function load() {
    try {
      setDoc(await api(profileUrl(name)));
      setLoadError(null);
    } catch (e) {
      setLoadError(e.message);
    }
  }

  // Refresh from disk when shown, but never over unsaved edits.
  const reload = useEffectEvent(() => {
    if (!dirty) load();
  });
  useEffect(() => {
    if (visible) reload();
  }, [visible]);

  function discard() {
    setChanges({});
    setText(null);
    setFailure(null);
    setResetSeq((n) => n + 1);
  }

  function edit(option, value) {
    setFailure(null);
    setSavedSince(undefined);
    const def = effectiveDefault(option, activeArch);
    const next = value === '' ? null : value;
    const original = doc.values[option.name] ?? null;
    const same =
      next === original ||
      (original === null &&
        (option.kind === 'onoff' || option.choices?.length > 0 || option.name === 'mtp-vocab-filter') &&
        next === def);
    setChanges((current) => {
      const { [option.name]: _, ...rest } = current;
      return same ? rest : { ...rest, [option.name]: next };
    });
  }

  async function save(andRestart = false) {
    setSaving(true);
    setFailure(null);
    const body =
      mode === 'form'
        ? { version: doc.version, set: Object.fromEntries(Object.entries(changes).map(([k, v]) => [k, v === '' || v == null ? null : v])) }
        : { version: doc.version, text };
    try {
      setDoc(await api(profileUrl(name), { method: 'PUT', body }));
      discard();
      const isActive = engine.profile === name && ['running', 'starting'].includes(engine.status);
      if (isActive) setSavedSince(engine.since);
      else notify(`Saved ${name}`);
      refresh();
      if (andRestart && engine.profile === name && engine.status === 'running') {
        onAction('restart');
      }
    } catch (e) {
      setFailure({ message: e.message, conflict: e.status === 409 });
    }
    setSaving(false);
  }

  async function switchPromptCacheToRam() {
    if (!doc || dirty || saving || switchingRam || schemaError || offline) return;
    setSwitchingRam(true);
    setFailure(null);
    try {
      const next = await api(profileUrl(name), {
        method: 'PUT',
        body: { version: doc.version, set: { 'prompt-cache': 'ram' } },
      });
      setDoc(next);
      setText(null);
      if (engine.profile === name && ['running', 'starting'].includes(engine.status)) setSavedSince(engine.since);
      notify(`Switched ${name} prompt-cache to ram`);
      refresh();
    } catch (e) {
      setFailure({ message: e.message, conflict: e.status === 409 });
    }
    setSwitchingRam(false);
  }

  const switchMode = (next) => {
    if (!next || next === mode) return;
    const go = () => {
      discard();
      setView(next);
    };
    if (!dirty) return go();
    ask({
      title: 'Discard unsaved changes?',
      body: 'Your unsaved edits will be lost.',
      confirm: 'Discard',
      danger: true,
      onConfirm: go,
    });
  };

  // Offer a restart while the engine process predating the save is still running (or backend marks stale).
  const offerRestart =
    !dirty &&
    engine.profile === name &&
    !['starting', 'stopping'].includes(engine.status) &&
    ((savedSince !== undefined && savedSince === engine.since) || Boolean(engine.stale));

  const isRunningProfile = engine.profile === name && engine.status === 'running';

  if (!doc || (!schema && !schemaError)) {
    return (
      <Box hidden={!visible}>
        {loadError ? <Alert severity="error">{loadError}</Alert> : <Skeleton variant="rounded" height={360} />}
      </Box>
    );
  }

  const searchFlex = { xs: '1 1 100%', sm: '1 1 10rem', md: '1 1 14rem' };
  const needle = query.trim().toLowerCase();

  // Build effective map for inactive dependency dimming and cross-field validation.
  const eff = {};
  for (const opt of flatOptions) {
    eff[opt.name] = effectiveValue(opt.name);
  }
  const totalCapNum = Number(eff['total-capacity']);
  const validationCtx = {
    totalCapacity: Number.isFinite(totalCapNum) && totalCapNum > 0 ? totalCapNum : 0,
  };

  const { quickSections, advancedSections, advancedTotal } = buildSectionList(schema, activeArch, needle);
  const matchedDeprecated =
    needle.length >= 3 ? DEPRECATED_NON_ALIAS_FLAGS.filter((f) => f.includes(needle)) : [];
  const optionResetKey = `${doc.version}:${resetSeq}`;
  const changedInAdvanced = advancedSections.reduce(
    (sum, s) => sum + s.options.filter((o) => o.name in changes).length,
    0,
  );
  const showRawToggle = showAdvanced || mode === 'raw';

  return (
    <Box sx={{ display: visible ? 'flex' : 'none', flexDirection: 'column', flex: 1 }}>
      {schemaError && (
        <Alert severity="warning" sx={{ mb: 1.5 }}>
          {schemaError} Read only.
        </Alert>
      )}
      {loadError && (
        <Alert severity="error" sx={{ mb: 1.5 }}>
          {loadError}
        </Alert>
      )}
      <PermissionsAlert
        env={env}
        weightsPath={weightsPath}
        cacheDir={cacheDir}
        promptCache={promptCache}
        issues={pathIssues || []}
        onOpenHelp={onOpenPermissions}
        onSwitchRamCache={schemaError || offline ? undefined : switchPromptCacheToRam}
        unsaved={dirty}
        switchingRam={switchingRam}
      />

      {visible &&
        toolbar &&
        !schemaError &&
        createPortal(
          <>
            {mode === 'form' ? (
              <SearchField
                label="Search settings"
                value={query}
                onChange={setQuery}
                sx={{
                  flex: searchFlex,
                  minWidth: 0,
                }}
              />
            ) : (
              <Box sx={{ flex: searchFlex, display: { xs: 'none', sm: 'block' } }} />
            )}
            {showRawToggle && (
              <ToggleButtonGroup
                disabled={saving || switchingRam}
                exclusive
                value={mode}
                onChange={(_, next) => switchMode(next)}
                aria-label="Editor mode"
                size="small"
                sx={{
                  display: 'inline-grid',
                  gridTemplateColumns: 'repeat(2, auto)',
                  '& .MuiToggleButton-root': { px: 1.5, height: 40, whiteSpace: 'nowrap', fontSize: '0.8rem' },
                }}
              >
                <ToggleButton value="form">Form</ToggleButton>
                <ToggleButton value="raw">
                  <CodeRounded sx={{ fontSize: 16, mr: 0.5 }} />
                  Raw text
                </ToggleButton>
              </ToggleButtonGroup>
            )}
          </>,
          toolbar,
        )}

      {mode === 'raw' ? (
        <Box
          component="textarea"
          aria-label={`${name}.conf`}
          value={text ?? doc.text}
          readOnly={Boolean(schemaError) || saving || switchingRam}
          spellCheck={false}
          onChange={(e) => {
            setText(e.target.value);
            setFailure(null);
            setSavedSince(undefined);
          }}
          sx={{
            width: '100%',
            flex: '1 1 0',
            minHeight: 280,
            resize: 'vertical',
            p: 2.5,
            border: '1px solid',
            borderColor: 'md.outlineVariant',
            borderRadius: '20px',
            bgcolor: 'md.surfaceContainerLowest',
            color: 'md.onSurface',
            fontFamily: mono,
            fontSize: '0.8125rem',
            lineHeight: 1.6,
            '&:focus-visible': { outline: 2, outlineStyle: 'solid', outlineColor: 'md.primary' },
          }}
        />
      ) : (
        <Box
          inert={saving || switchingRam}
          sx={{
            display: 'flex',
            flexDirection: 'column',
            gap: 2,
            minWidth: 0,
            '& :is(input, button, [role="combobox"])': { scrollMarginBottom: failure ? 'calc(20dvh + 12rem)' : '6.5rem' },
          }}
        >
          {needle && !quickSections.length && !advancedSections.length && !matchedDeprecated.length && (
            <Empty icon={SearchOffRounded} title="No matching settings" />
          )}

          {matchedDeprecated.length > 0 && (
            <Alert
              severity="info"
              action={
                !schemaError && (
                  <Button color="inherit" size="small" onClick={() => switchMode('raw')} sx={{ whiteSpace: 'nowrap' }}>
                    Raw text
                  </Button>
                )
              }
            >
              Deprecated {matchedDeprecated.length === 1 ? 'flag' : 'flags'}:{' '}
              <Box component="span" sx={{ fontFamily: mono, fontSize: '0.8rem' }}>
                {matchedDeprecated.join(', ')}
              </Box>
              . Hidden from the form; edit {matchedDeprecated.length === 1 ? 'it' : 'them'} in Raw text mode if needed.
            </Alert>
          )}

          {quickSections.map((section) => (
            <SectionCard
              key={section.id}
              section={section}
              name={name}
              changes={changes}
              docValues={doc.values}
              paths={paths}
              activeArch={activeArch}
              eff={eff}
              validationCtx={validationCtx}
              showAdvancedBadge={Boolean(needle)}
              resetKey={optionResetKey}
              onEdit={edit}
              onBrowseLora={onBrowseLora}
            />
          ))}

          {!needle && advancedTotal > 0 && (
            <Box
              component="label"
              sx={[
                cardSurface('neutral'),
                {
                  display: 'flex',
                  alignItems: 'center',
                  gap: 1.25,
                  px: { xs: 1.75, sm: 2.25 },
                  py: 1.25,
                  borderRadius: '16px',
                  cursor: 'pointer',
                  userSelect: 'none',
                  borderColor: showAdvanced ? 'md.primary' : 'md.outlineVariant',
                },
              ]}
            >
              <ExpandMoreRounded
                sx={{
                  fontSize: 20,
                  color: 'md.onSurfaceVariant',
                  transform: showAdvanced ? 'rotate(180deg)' : 'none',
                  transition: 'transform 160ms ease',
                  flexShrink: 0,
                }}
              />
              <Box sx={{ flex: 1, minWidth: 0 }}>
                <Box sx={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 0.75 }}>
                  <Typography variant="body2" sx={{ fontWeight: 600 }}>
                    Advanced settings
                  </Typography>
                  <Chip
                    size="small"
                    variant="outlined"
                    label={`${advancedTotal} settings`}
                    sx={{ height: 20, fontSize: '0.7rem' }}
                  />
                  {changedInAdvanced > 0 && (
                    <Chip
                      size="small"
                      color="primary"
                      label={`${changedInAdvanced} changed`}
                      sx={{ height: 20, fontSize: '0.7rem', fontWeight: 600 }}
                    />
                  )}
                </Box>
                <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 0.25 }}>
                  Defaults are tuned for Strix Halo. Change only if you need specific scheduling, caching, or speculative-decoding overrides.
                </Typography>
              </Box>
              <Switch
                checked={showAdvanced}
                onChange={(e) => setShowAdvanced(e.target.checked)}
                slotProps={{ input: { 'aria-label': 'Show advanced settings' } }}
              />
            </Box>
          )}

          {(showAdvanced || Boolean(needle)) &&
            advancedSections.map((section) => (
              <SectionCard
                key={section.id}
                section={section}
                name={name}
                changes={changes}
                docValues={doc.values}
                paths={paths}
                activeArch={activeArch}
                eff={eff}
                validationCtx={validationCtx}
                showAdvancedBadge={Boolean(needle)}
                resetKey={optionResetKey}
                onEdit={edit}
                onBrowseLora={onBrowseLora}
              />
            ))}
        </Box>
      )}

      {(dirty || failure || offerRestart) && (
        <Box sx={{ position: mode === 'raw' ? 'static' : 'sticky', bottom: { xs: 'calc(76px + env(safe-area-inset-bottom))', sm: 16 }, zIndex: 2, mt: 2 }}>
          <Box
            sx={{
              maxWidth: 760,
              mx: 'auto',
              p: 1.5,
              borderRadius: '16px',
              bgcolor: 'md.surfaceContainerHighest',
              boxShadow: '0 4px 8px 3px rgb(0 0 0 / .12), 0 1px 3px rgb(0 0 0 / .2)',
            }}
          >
            {failure && (
              <Alert severity="error" sx={{ mb: 1, alignItems: 'flex-start' }}>
                <Box sx={{ maxHeight: 'min(160px, 20dvh)', overflow: 'auto', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
                  {failure.message}
                </Box>
                {failure.conflict && (
                  <Box>
                    <Button
                      size="small"
                      variant="outlined"
                      sx={{ mt: 1, whiteSpace: 'normal', height: 'auto', minHeight: 40, py: 0.5 }}
                      onClick={() => {
                        discard();
                        load();
                      }}
                    >
                      Discard my edits and reload
                    </Button>
                  </Box>
                )}
              </Alert>
            )}
            <Box role="status" sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'flex-end', gap: 1 }}>
              <Typography variant="subtitle2" sx={{ flex: '1 1 8rem', px: 1, overflowWrap: 'anywhere' }}>
                {offerRestart
                  ? startProblem
                    ? `Saved. ${startProblem}`
                    : 'Saved. Restart to apply.'
                  : mode === 'raw'
                    ? 'Unsaved changes'
                    : `${edits} unsaved ${edits === 1 ? 'change' : 'changes'}`}
              </Typography>
              {offerRestart ? (
                <>
                  <Button variant="text" onClick={() => setSavedSince(undefined)}>
                    Later
                  </Button>
                  <Button
                    variant="contained"
                    startIcon={<RestartAltRounded />}
                    disabled={offline || Boolean(startProblem)}
                    onClick={() => onAction('restart')}
                  >
                    Restart engine
                  </Button>
                </>
              ) : (
                <>
                  <Button variant="text" disabled={!dirty || saving} onClick={discard}>
                    Discard
                  </Button>
                  <Button
                    variant={isRunningProfile ? 'outlined' : 'contained'}
                    loading={saving}
                    disabled={!dirty || offline || switchingRam || Boolean(schemaError)}
                    onClick={() => save(false)}
                  >
                    Save
                  </Button>
                  {isRunningProfile && (
                    <Button
                      variant="contained"
                      startIcon={<RestartAltRounded />}
                      loading={saving}
                      disabled={!dirty || offline || switchingRam || Boolean(schemaError) || Boolean(startProblem)}
                      onClick={() => save(true)}
                    >
                      Save &amp; restart
                    </Button>
                  )}
                </>
              )}
            </Box>
          </Box>
        </Box>
      )}
    </Box>
  );
}

export default function Settings({ active, data, offline, selected, onSelect, scanDirsCount = 0, pathsVersion = 0, onOpenSetup, ...rest }) {
  const [schema, setSchema] = useState(null);
  const [schemaError, setSchemaError] = useState(null);
  const [paths, setPaths] = useState({});
  const [query, setQuery] = useState('');
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [visited, setVisited] = useState([]);
  const [editors, setEditors] = useState({});
  const [toolbar, setToolbar] = useState(null);
  const [permsOpen, setPermsOpen] = useState(false);
  const [loraDialog, setLoraDialog] = useState(null);
  const [localPathsTick, setLocalPathsTick] = useState(0);

  const names = data?.profiles.map((p) => p.name) ?? [];
  const current = [selected, data?.engine.profile].find((n) => names.includes(n)) ?? names[0];
  const checker = data?.engine.checker_ok;

  // Editors stay mounted once opened, so edits survive switching profile or page.
  if (active && current && !visited.includes(current)) setVisited([...visited, current]);

  useEffect(() => {
    if (!active || schema) return;
    api('/api/schema').then(
      (next) => {
        setSchema(next);
        setSchemaError(null);
      },
      (e) => setSchemaError(e.message),
    );
  }, [active, schema, checker]);

  useEffect(() => {
    if (!active || offline) return;
    api('/api/paths').then(setPaths, () => {});
  }, [active, offline, pathsVersion, localPathsTick]);

  const unsaved = names.some((n) => editors[n]?.dirty);
  useEffect(() => {
    if (!unsaved) return undefined;
    const warn = (e) => e.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [unsaved]);

  return (
    <section aria-labelledby="settings-heading" style={{ display: active ? 'flex' : 'none', flexDirection: 'column', flex: 1, gap: 16 }}>
      <Typography id="settings-heading" component="h2" sx={srOnly}>
        Settings
      </Typography>

      {/* Profile selector + search toolbar */}
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: { xs: 1, sm: 1.5 } }}>
        {current && (
          <TextField
            select
            label="Editing profile"
            value={current}
            onChange={(e) => onSelect(e.target.value)}
            slotProps={{ select: { renderValue: (name) => name } }}
            sx={{
              flex: { xs: '1 1 100%', sm: '0 0 auto' },
              minWidth: { sm: 248 },
              maxWidth: { sm: 360 },
              '& .MuiInputLabel-root': { pointerEvents: 'none' },
              '& .MuiOutlinedInput-root': { minHeight: 48, borderRadius: '12px' },
              '& .MuiOutlinedInput-root .MuiSelect-select': {
                display: 'flex',
                alignItems: 'center',
                boxSizing: 'border-box',
                minHeight: 48,
                pl: 1.5,
                pr: '36px !important',
                py: 0.5,
                lineHeight: 1.25,
                whiteSpace: 'nowrap',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
              },
            }}
          >
            {names.map((n) => (
              <MenuItem key={n} value={n}>
                {n}
                {n === data.engine.profile && ' (active)'}
                {editors[n]?.dirty && ' (unsaved)'}
              </MenuItem>
            ))}
          </TextField>
        )}
        <Box ref={setToolbar} sx={{ display: 'contents' }} />
      </Box>

      {!data && <Skeleton variant="rounded" height={360} />}
      {data && !names.length && <Empty icon={TuneRounded} title="No profiles" />}

      {visited
        .filter((n) => names.includes(n))
        .map((name) => (
          <Editor
            key={name}
            {...rest}
            name={name}
            visible={active && name === current}
            profile={data.profiles.find((p) => p.name === name)}
            env={data.env}
            onOpenPermissions={() => setPermsOpen(true)}
            toolbar={toolbar}
            schema={schema}
            schemaError={schemaError}
            paths={paths}
            query={query}
            setQuery={setQuery}
            showAdvanced={showAdvanced}
            setShowAdvanced={setShowAdvanced}
            engine={data.engine}
            offline={offline}
            onDirty={(n, value) => setEditors((d) => ({ ...d, [n]: value }))}
            onBrowseLora={(payload) => setLoraDialog(payload)}
          />
        ))}

      {/* Global System / Web UI tools, clearly separated from per-profile settings */}
      <Box
        component="section"
        aria-labelledby="settings-system-heading"
        sx={[
          cardSurface('neutral'),
          {
            mt: 1,
            p: { xs: 1.75, sm: 2.25 },
            borderRadius: '20px',
            display: 'grid',
            gap: 1.5,
          },
        ]}
      >
        <Box>
          <Typography id="settings-system-heading" variant="subtitle2" component="h3" sx={{ fontWeight: 700 }}>
            System / Web UI
          </Typography>
          <Typography variant="caption" color="text.secondary">
            Global controls that apply to the web panel and host environment, not just the selected profile.
          </Typography>
        </Box>
        <Box
          sx={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: 1,
            '& .MuiButton-root': {
              minHeight: 40,
              height: 'auto',
              py: 0.5,
              borderRadius: '10px',
              px: { xs: 1.25, sm: 1.75 },
              whiteSpace: 'nowrap',
            },
          }}
        >
          <Button
            size="small"
            variant="outlined"
            startIcon={<LockOutlined />}
            onClick={() => setPermsOpen(true)}
          >
            Permissions help
          </Button>
          <DiagExport />
          <NetworkSettings unsaved={unsaved} />
          {onOpenSetup && (
            <>
              <Button
                size="small"
                variant="outlined"
                startIcon={<FolderOutlined />}
                onClick={() => onOpenSetup(1)}
              >
                Scan folders ({scanDirsCount || 1})
              </Button>
              <Button
                size="small"
                variant="outlined"
                startIcon={<RestartAltRounded />}
                onClick={() => onOpenSetup(0)}
              >
                Repeat setup
              </Button>
            </>
          )}
        </Box>
        <Divider />
        <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 2.5 }}>
          <AutostartSetting />
          <UpdateSetting />
        </Box>
      </Box>

      <PermissionsDialog
        open={permsOpen}
        onClose={() => setPermsOpen(false)}
        env={data?.env}
        weightsPath={editors[current]?.weightsPath ?? data?.profiles.find((p) => p.name === current)?.weights}
        cacheDir={editors[current]?.cacheDir}
        promptCache={editors[current]?.promptCache}
        issues={data?.profiles.find((p) => p.name === current)?.path_issues}
      />
      {loraDialog && (
        <LoraBrowser
          open
          onClose={() => setLoraDialog(null)}
          arch={loraDialog.arch}
          profileName={loraDialog.profileName}
          weightsPath={loraDialog.weightsPath}
          modelId={loraDialog.modelId}
          currentValue={loraDialog.currentValue}
          onSelect={(val) => {
            loraDialog.apply(val);
            setLoraDialog((prev) => (prev ? { ...prev, currentValue: val } : prev));
          }}
          onPathsChanged={() => setLocalPathsTick((t) => t + 1)}
        />
      )}
    </section>
  );
}

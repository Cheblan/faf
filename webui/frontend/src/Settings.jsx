import LoraBrowser from './LoraBrowser.jsx';
import MemoryBar, { useMemory } from './MemoryBar.jsx';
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
import { memo, useCallback, useEffect, useEffectEvent, useRef, useState } from 'react';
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
  if (s === 'auto') return ['auto'];
  const picked = new Set(['en']);
  for (const part of s.split('+')) {
    const t = VOCAB_ALIASES[part.trim()] ?? part.trim();
    if (t === 'all') return ['all'];
    if (VOCAB_ORDER.has(t)) picked.add(t);
  }
  return [...picked].sort((a, b) => VOCAB_ORDER.get(a) - VOCAB_ORDER.get(b));
}

function nextVocabFilter(prev, nextArr) {
  for (const single of ['auto', 'all']) {
    if (!prev.includes(single) && nextArr.includes(single)) return single;
  }
  const picked = new Set(nextArr.filter((t) => VOCAB_ORDER.has(t)));
  if (picked.size === 0) return 'en';
  picked.add('en');
  return [...picked].sort((a, b) => VOCAB_ORDER.get(a) - VOCAB_ORDER.get(b)).join('+');
}

const EMPTY_LAYOUT = {};

function effectiveDefault(option, arch, layout) {
  const overrides = arch && layout?.model_defaults?.[arch];
  if (overrides && Object.hasOwn(overrides, option.name)) return overrides[option.name];
  return option.default;
}

function defaultPlaceholder(option, arch, layout) {
  const def = effectiveDefault(option, arch, layout);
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

function choiceLabel(option, choice, arch, layout) {
  const custom = layout?.meta?.[option.name]?.choices_label?.[choice];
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

function OptionHelp({ option, arch, layout }) {
  const def = effectiveDefault(option, arch, layout);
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
  if (option.name === 'total-capacity' && n > 0 && ctx.slotCapacity > 0 && n < ctx.slotCapacity) {
    return `Must be ≥ slot context (${count(ctx.slotCapacity)} tokens), or 0 for unconstrained.`;
  }
  return null;
}

function evalDisabledReason(name, effective, layout) {
  for (const rule of layout?.disabled_when ?? []) {
    if (rule.exclude?.includes(name)) continue;
    const hit = rule.targets?.includes(name) || rule.target_prefixes?.some((p) => name.startsWith(p));
    if (!hit) continue;
    const raw = effective && Object.hasOwn(effective, rule.when_key) && effective[rule.when_key] != null
      ? effective[rule.when_key]
      : (rule.default_value ?? '');
    const val = String(raw ?? '');
    const trimmed = val.trim();
    const num = trimmed === '' ? Number.NaN : Number(trimmed);
    const matched =
      rule.op === 'empty_or_eq' ? trimmed === '' || trimmed === rule.value
        : rule.op === 'eq' ? val === rule.value
          : rule.op === 'neq' ? val !== rule.value
            : rule.op === 'le_zero' ? !Number.isFinite(num) || num <= 0
              : false;
    if (matched) return rule.reason;
  }
  return null;
}

function formatSliderValue(def, val) {
  if (!Number.isFinite(val)) return '';
  const unit = def.unit || '';
  if (def.mode === 'stops') {
    if (val <= 0) return def.zero_label || `0${unit}`;
    if (unit === 's' && Number.isInteger(val)) {
      if (val % 3600 === 0) return `${val / 3600}h`;
      if (val % 60 === 0) return `${val / 60}m`;
      return `${val}s`;
    }
    return `${val}${unit}`;
  }
  const rounded = Number(val.toFixed(2));
  return `${rounded === 0 ? 0 : rounded}${unit}`;
}

function Option({
  id,
  option,
  value,
  changed,
  paths,
  arch,
  layout,
  disabledReason,
  warning,
  validationCtx,
  isAdvancedBadge,
  originalUnset = false,
  resetKey,
  onChange,
  onBrowseLora,
}) {
  const [reveal, setReveal] = useState(false);
  const [selectOpen, setSelectOpen] = useState(false);
  const [cleared, setCleared] = useState(false);
  const [focused, setFocused] = useState(false);
  const [typedInFocus, setTypedInFocus] = useState(false);
  useEffect(() => {
    setCleared(false);
    setTypedInFocus(false);
  }, [resetKey]);
  const meta = layout?.meta?.[option.name] || {};
  const sliderDef = layout?.sliders?.[option.name];
  const def = effectiveDefault(option, arch, layout);
  const defDisplay = defaultPlaceholder(option, arch, layout);
  const unset = value == null;
  const isDefault = matchesDefault(option, value, def);
  const wide = Boolean(meta.wide) || option.kind === 'path' || option.kind === 'path_or_off';
  const isDisabled = Boolean(disabledReason);
  const error = problem(option, value, validationCtx);
  const mark = changed ? (unset ? 'resets to default' : 'changed') : null;
  const limits = isNumber(option) && range(option);
  const isOffSentinel = (option.name === 'lora' || option.name === 'api-key') && (value === 'off' || value == null || value === '');
  useEffect(() => {
    if (option.secret && isOffSentinel) setReveal(false);
  }, [option.secret, isOffSentinel]);

  const showReset =
    (!unset && (!isDefault || (changed && originalUnset))) ||
    (cleared && !option.secret && (!wide || Boolean(sliderDef)) && def != null && def !== '');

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
          <OptionHelp option={option} arch={arch} layout={layout} />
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

  if (sliderDef && (sliderDef.mode !== 'stops' || sliderDef.stops?.length > 0)) {
    const isStops = sliderDef.mode === 'stops';
    const unit = sliderDef.unit || meta.unit || '';
    const stops = isStops ? sliderDef.stops : [];
    const sliderMin = isStops ? stops[0] : (sliderDef.min ?? 0);
    const sliderMax = isStops ? stops[stops.length - 1] : (sliderDef.max ?? 1);
    const minLabel = sliderDef.min_label || sliderDef.marks?.[0]?.label || formatSliderValue(sliderDef, sliderMin);
    const maxLabel = sliderDef.max_label || sliderDef.marks?.at(-1)?.label || formatSliderValue(sliderDef, sliderMax);
    const rawVal = cleared && value == null ? '' : (value ?? def ?? String(sliderMin));
    const parsedNum = rawVal.trim() === '' ? Number.NaN : Number(rawVal);
    const hasValidNum = Number.isFinite(parsedNum);
    const defNum = Number(def);
    const nearestIdx = (v) => {
      if (v <= stops[0]) return 0;
      if (v >= sliderMax) return stops.length - 1;
      let best = 0;
      let bestDiff = Math.abs(stops[0] - v);
      for (let i = 1; i < stops.length; i++) {
        const d = Math.abs(stops[i] - v);
        if (d < bestDiff) {
          bestDiff = d;
          best = i;
        }
      }
      return best;
    };
    const linearFallback = Number.isFinite(defNum) ? Math.min(sliderMax, Math.max(sliderMin, defNum)) : sliderMin;
    const sliderVal = isStops
      ? (hasValidNum ? nearestIdx(parsedNum) : 0)
      : (hasValidNum ? Math.min(sliderMax, Math.max(sliderMin, parsedNum)) : linearFallback);
    const marks = isStops
      ? stops.map((_, i) => ({ value: i }))
      : Array.from({ length: 5 }, (_, i) => ({ value: Number((sliderMin + ((sliderMax - sliderMin) * i) / 4).toFixed(4)) }));
    const labelFor = (v) => formatSliderValue(sliderDef, isStops ? (stops[v] ?? sliderMin) : v);
    const showOverflow = hasValidNum && parsedNum > sliderMax && !error;
    const captionId = error || showOverflow ? `${id}-caption` : undefined;
    const overflowText = isStops
      ? `Slider tops out at ${maxLabel} (${sliderMax}${unit}); typed value ${rawVal}${unit} will be saved.`
      : `Slider tops out at ${maxLabel}; typed value ${rawVal}${unit} will be saved${
          sliderDef.hard_max != null ? ` (allowed range ${sliderMin}–${sliderDef.hard_max}${unit})` : ''
        }.`;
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
              {minLabel}
            </Typography>
            <Slider
              size="small"
              disabled={isDisabled}
              min={isStops ? 0 : sliderMin}
              max={isStops ? stops.length - 1 : sliderMax}
              step={isStops ? 1 : (sliderDef.step ?? 0.05)}
              marks={marks}
              value={sliderVal}
              valueLabelDisplay="auto"
              valueLabelFormat={labelFor}
              getAriaValueText={labelFor}
              aria-label={meta.label || option.name}
              onChange={(_, next) => {
                const n = Array.isArray(next) ? next[0] : next;
                setCleared(false);
                onChange(isStops ? String(stops[n] ?? sliderMin) : Number(n.toFixed(2)).toString());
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
              {maxLabel}
            </Typography>
          </Box>
          <Divider orientation="vertical" flexItem sx={{ borderColor: 'md.outlineVariant' }} />
          <Box sx={{ width: isStops ? { xs: 84, sm: 108 } : { xs: 76, sm: 92 }, flexShrink: 0, display: 'flex', alignItems: 'center', height: '100%', pr: 1.5 }}>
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
              placeholder={def ?? String(sliderMin)}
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
              {unit}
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
            {overflowText}
          </Typography>
        )}
        {warningLine}
      </Box>
    );
  }

  if (option.name === 'mtp-vocab-filter') {
    const selected = parseVocabFilter(value ?? def);
    const allSelected = selected.includes('all');
    const single = allSelected || selected.includes('auto');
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
          <MenuItem value="auto" dense>
            <Checkbox size="small" checked={selected.includes('auto')} sx={{ p: 0.5, mr: 1 }} />
            <Typography variant="body2" sx={{ fontFamily: mono, fontWeight: 600, mr: 1 }}>auto</Typography>
            <Typography variant="caption" color="md.onSurfaceVariant">Follows the conversation</Typography>
          </MenuItem>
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
                checked={!single && selected.includes(b.id)}
                disabled={!single && b.id === 'en'}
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
              {choiceLabel(option, c, arch, layout)}
              {c === def ? ' (default)' : ''}
            </MenuItem>
          ))}
        </TextField>
        {warningLine}
      </Box>
    );
  }

function inferLoraPathArch(p, loraArchMap) {
  if (!p || p === 'off') return '';
  if (loraArchMap?.[p]) return String(loraArchMap[p]).toLowerCase();
  const hint = String(p).toLowerCase();
  if (hint.includes('mistral5') || hint.includes('nemochonk') || hint.includes('breadchonk')) return 'mistral5';
  if (hint.includes('qwen3.8') || hint.includes('qwen38') || hint.includes('flash-next') || hint.includes('qwen4exp')) return 'qwen4exp';
  if (hint.includes('qwen4') || hint.includes('qwen4moe') || hint.includes('35b-a3b')) return 'qwen4moe';
  return '';
}

const isPathOption = option.kind === 'path' || option.kind === 'path_or_off';
  const rawPathOptions = isPathOption ? (paths?.[option.name] ?? []) : [];
  const targetArch = String(arch || '').trim().toLowerCase();
  const pathOptions =
    option.name === 'lora'
      ? rawPathOptions.filter((p) => {
          if (p === 'off' || p === value) return true;
          const ea = inferLoraPathArch(p, paths?.lora_arch);
          return !targetArch || !ea || ea === targetArch;
        })
      : rawPathOptions;
  if (isPathOption && pathOptions.length > 0) {
    const displayedPath = option.name === 'lora' && isOffSentinel && !(focused && typedInFocus) ? '' : (value ?? '');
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
          onChange={(_, next) => {
            setTypedInFocus(false);
            onChange(next ?? '');
          }}
          onInputChange={(_, next, reason) => {
            if (reason === 'input') {
              setTypedInFocus(true);
              onChange(next);
            }
          }}
          filterOptions={(opts, state) => {
            const q = state.inputValue.trim().toLowerCase();
            if (!q || !typedInFocus || opts.includes(state.inputValue)) return opts;
            return opts.filter((o) => o.toLowerCase().includes(q));
          }}
          renderOption={({ key, ...props }, opt) => (
            <Box component="li" {...props} key={opt} sx={{ fontFamily: mono, fontSize: '0.8125rem' }}>
              {option.name === 'lora' && opt === 'off' ? 'off (no adapter)' : opt}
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
              onFocus={(e) => {
                setFocused(true);
                setTypedInFocus(false);
                params.onFocus?.(e);
              }}
              onBlur={(e) => {
                setFocused(false);
                setTypedInFocus(false);
                params.onBlur?.(e);
              }}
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
                          setTypedInFocus(false);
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
                          onClick={(e) => {
                            e.stopPropagation();
                            setSelectOpen(false);
                            onBrowseLora();
                          }}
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
  const suppressOff = isOffSentinel && !(focused && typedInFocus);
  const displayedValue =
    option.name === 'lora' && suppressOff
      ? ''
      : option.name === 'api-key' && suppressOff
        ? ''
        : option.name === 'uncensor-spec' && (value == null || value === '' || (value === 'builtin' && !(focused && typedInFocus)))
          ? ''
          : cleared && value == null
            ? ''
            : (value ?? (editableDefault ? def : ''));
  const maskPassword = option.secret && !reveal && !suppressOff;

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
        onFocus={() => {
          setFocused(true);
          setTypedInFocus(false);
        }}
        onBlur={() => {
          setFocused(false);
          setTypedInFocus(false);
        }}
        onChange={(e) => {
          setTypedInFocus(true);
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

const MemoOption = memo(
  function MemoOption({ onEdit, onBrowseLora, option, ...rest }) {
    const browseRef = useRef(onBrowseLora);
    browseRef.current = onBrowseLora;
    const handleChange = useCallback((nextVal) => onEdit(option, nextVal), [onEdit, option]);
    const handleBrowse = useCallback(() => browseRef.current?.(), []);
    return (
      <Option
        {...rest}
        option={option}
        onChange={handleChange}
        onBrowseLora={onBrowseLora ? handleBrowse : undefined}
      />
    );
  },
  (a, b) =>
    a.option === b.option &&
    a.changed === b.changed &&
    a.value === b.value &&
    a.disabledReason === b.disabledReason &&
    a.warning === b.warning &&
    a.isAdvancedBadge === b.isAdvancedBadge &&
    a.originalUnset === b.originalUnset &&
    a.resetKey === b.resetKey &&
    a.paths === b.paths &&
    a.arch === b.arch &&
    a.layout === b.layout &&
    a.onEdit === b.onEdit &&
    a.validationCtx?.totalCapacity === b.validationCtx?.totalCapacity &&
    a.validationCtx?.slotCapacity === b.validationCtx?.slotCapacity,
);

function buildSectionList(schema, arch, needle) {
  if (!schema) return { quickSections: [], advancedSections: [], advancedTotal: 0 };
  const layout = schema.layout ?? EMPTY_LAYOUT;
  const deprecated = new Set(layout.deprecated ?? []);
  const hidden = new Set(layout.hidden_by_arch?.[arch] ?? []);
  const quickGroups = layout.quick_groups ?? [];
  const advancedGroups = layout.advanced_groups ?? [];
  const quickKeySet = new Set(quickGroups.flatMap((g) => g.keys));
  const advancedKeySet = new Set(advancedGroups.flatMap((g) => g.keys));
  const optionMeta = layout.meta ?? EMPTY_LAYOUT;

  const byName = new Map();
  for (const g of schema.groups) {
    for (const o of g.options) {
      if (deprecated.has(o.name)) continue;
      if (hidden.has(o.name)) continue;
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

  const quickSections = buildFromDefs(quickGroups, false);
  const advancedSections = buildFromDefs(advancedGroups, true);

  // Gracefully retain any future schema flag not yet categorized inside Server & Logging.
  const leftovers = [];
  for (const [name, opt] of byName) {
    if (!assigned.has(name) && !quickKeySet.has(name) && !advancedKeySet.has(name)) {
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
    const meta = optionMeta[opt.name] || {};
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

function SectionCard({ section, name, changes, docValues, paths, activeArch, layout, eff, validationCtx, showAdvancedBadge, resetKey, onEdit, onBrowseLora }) {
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
            <MemoOption
              key={option.name}
              id={`${name}--${option.name}`}
              option={option}
              changed={changed}
              paths={paths}
              arch={activeArch}
              layout={layout}
              value={val}
              disabledReason={evalDisabledReason(option.name, eff, layout)}
              warning={warn}
              validationCtx={validationCtx}
              isAdvancedBadge={showAdvancedBadge && section.isAdvanced}
              originalUnset={docValues[option.name] == null}
              resetKey={resetKey}
              onEdit={onEdit}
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
  memory,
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
  const [dismissedStaleKey, setDismissedStaleKey] = useState(null);
  const [resetSeq, setResetSeq] = useState(0);

  // Without the checker there is no schema: show the file, read only.
  const mode = schemaError ? 'raw' : view;
  const edits = mode === 'form' ? Object.keys(changes).length : Number(text !== null && text !== doc?.text);
  const dirty = edits > 0;

  const layout = schema?.layout ?? EMPTY_LAYOUT;
  const modelDefaults = layout.model_defaults ?? EMPTY_LAYOUT;
  const activeWeights = doc ? ('weights' in changes ? changes.weights : doc.values.weights) : undefined;
  const activeModelId = doc ? ('model-id' in changes ? changes['model-id'] : doc.values['model-id']) : '';
  const savedArch = activeWeights === doc?.values?.weights ? profile?.arch : '';
  const detectedArch = (activeWeights && paths?.weights_arch?.[activeWeights]) || savedArch || '';
  const activeArch = (() => {
    const a = String(detectedArch).trim().toLowerCase();
    if (a && Object.hasOwn(modelDefaults, a)) return a;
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
    return opt ? effectiveDefault(opt, activeArch, layout) : undefined;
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
    return opt ? effectiveDefault(opt, activeArch, layout) : undefined;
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
    const def = effectiveDefault(option, activeArch, layout);
    const next = value === '' ? null : value;
    const original = doc.values[option.name] ?? null;
    const same =
      next === original ||
      (original === null &&
        (option.kind === 'onoff' ||
          option.kind === 'path_or_off' ||
          option.kind === 'text_or_off' ||
          option.choices?.length > 0 ||
          option.name === 'mtp-vocab-filter' ||
          option.name === 'uncensor-spec') &&
        next === def);
    setChanges((current) => {
      const { [option.name]: _, ...rest } = current;
      return same ? rest : { ...rest, [option.name]: next };
    });
  }
  const editRef = useRef(edit);
  editRef.current = edit;
  const stableEdit = useCallback((option, value) => editRef.current(option, value), []);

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
      setDismissedStaleKey(null);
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
      setDismissedStaleKey(null);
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

  const hiddenByArch = new Set(layout.hidden_by_arch?.[activeArch] ?? []);
  const hiddenEditCount = mode === 'form' ? Object.keys(changes).filter((k) => hiddenByArch.has(k)).length : 0;

  // Offer a restart while the engine process predating the save is still running (or backend marks stale).
  const staleKey = `${engine.since ?? ''}:${doc?.version ?? ''}`;
  const offerRestart =
    !dirty &&
    engine.profile === name &&
    !['starting', 'stopping'].includes(engine.status) &&
    ((savedSince !== undefined && savedSince === engine.since) ||
      (Boolean(engine.stale) && dismissedStaleKey !== staleKey));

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
  const slotCapNum = Number(eff['slot-capacity']);
  const validationCtx = {
    totalCapacity: Number.isFinite(totalCapNum) && totalCapNum > 0 ? totalCapNum : 0,
    slotCapacity: Number.isFinite(slotCapNum) && slotCapNum > 0 ? slotCapNum : 0,
  };

  const { quickSections, advancedSections, advancedTotal } = buildSectionList(schema, activeArch, needle);
  const deprecatedAliases = new Set(layout.deprecated_aliases ?? []);
  const deprecatedNonAliasFlags = (layout.deprecated ?? []).filter((f) => !deprecatedAliases.has(f));
  const matchedDeprecated =
    needle.length >= 3 ? deprecatedNonAliasFlags.filter((f) => f.includes(needle)) : [];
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
            '& :is(input, button, [role="combobox"])': {
              scrollMarginTop: '9.5rem',
              scrollMarginBottom: failure ? 'calc(20dvh + 12rem)' : '6.5rem',
            },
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

          {memory && !offline && (() => {
            const marginOption = flatOptions.find((o) => o.name === 'prompt-cache-ram-margin-gib');
            return (
              <Box
                sx={(theme) => ({
                  position: 'sticky',
                  top: 0,
                  zIndex: 5,
                  mx: { xs: -1.5, sm: -2 },
                  px: { xs: 1.5, sm: 2 },
                  pt: { xs: 1, sm: 1.25 },
                  pb: 1.75,
                  mb: -1.25,
                  contain: 'layout style',
                  background: `linear-gradient(180deg, ${theme.vars.palette.md.surface} 0%, ${theme.vars.palette.md.surface} 74%, color-mix(in srgb, ${theme.vars.palette.md.surface} 0%, transparent) 100%)`,
                  '& > section': {
                    boxShadow: '0 10px 24px -6px rgb(0 0 0 / 0.65), 0 2px 6px rgb(0 0 0 / 0.4)',
                  },
                })}
              >
                <MemoryBar
                  role="hero"
                  memory={memory}
                  preview={{
                    eff,
                    profile,
                    arch: activeArch,
                    isRunningProfile,
                  }}
                  onChangeMarginGiB={
                    !schemaError && !offline && marginOption
                      ? (gib) => edit(marginOption, String(gib))
                      : undefined
                  }
                />
              </Box>
            );
          })()}

          {quickSections.map((section) => (
            <SectionCard
              key={section.id}
              section={section}
              name={name}
              changes={changes}
              docValues={doc.values}
              paths={paths}
              activeArch={activeArch}
              layout={layout}
              eff={eff}
              validationCtx={validationCtx}
              showAdvancedBadge={Boolean(needle)}
              resetKey={optionResetKey}
              onEdit={stableEdit}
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
                layout={layout}
                eff={eff}
                validationCtx={validationCtx}
                showAdvancedBadge={Boolean(needle)}
                resetKey={optionResetKey}
                onEdit={stableEdit}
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
                    : hiddenEditCount > 0
                      ? `${edits} unsaved ${edits === 1 ? 'change' : 'changes'} (${hiddenEditCount} hidden for ${activeArch})`
                      : `${edits} unsaved ${edits === 1 ? 'change' : 'changes'}`}
              </Typography>
              {offerRestart ? (
                <>
                  <Button
                    variant="text"
                    onClick={() => {
                      setSavedSince(undefined);
                      setDismissedStaleKey(staleKey);
                    }}
                  >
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
  const lastNotifiedLoraJobRef = useRef('');
  const { memory } = useMemory(active && !offline, 2000);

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
            memory={memory}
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
          onPathsChanged={(completedJob) => {
            if (completedJob?.state === 'complete' && completedJob.path) {
              const jobKey = `${completedJob.repo || ''}|${completedJob.subfolder || ''}|${completedJob.path}|${completedJob.finished_at || ''}`;
              if (lastNotifiedLoraJobRef.current === jobKey) return;
              lastNotifiedLoraJobRef.current = jobKey;
            } else {
              lastNotifiedLoraJobRef.current = '';
            }
            setLocalPathsTick((t) => t + 1);
          }}
        />
      )}
    </section>
  );
}

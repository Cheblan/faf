import LoraBrowser from './LoraBrowser.jsx';
import AutostartSetting from './AutostartSetting.jsx';
import DiagExport from './DiagExport.jsx';
import NetworkSettings from './NetworkSettings.jsx';
import { UpdateSetting } from './UpdateCheck.jsx';
import ArrowDropDownRounded from '@mui/icons-material/ArrowDropDownRounded';
import FolderOutlined from '@mui/icons-material/FolderOutlined';
import LockOutlined from '@mui/icons-material/LockOutlined';
import RestartAltRounded from '@mui/icons-material/RestartAltRounded';
import SearchOffRounded from '@mui/icons-material/SearchOffRounded';
import TuneRounded from '@mui/icons-material/TuneRounded';
import UndoRounded from '@mui/icons-material/UndoRounded';
import VisibilityOffRounded from '@mui/icons-material/VisibilityOffRounded';
import VisibilityRounded from '@mui/icons-material/VisibilityRounded';
import Alert from '@mui/material/Alert';
import Autocomplete from '@mui/material/Autocomplete';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import ButtonBase from '@mui/material/ButtonBase';
import Checkbox from '@mui/material/Checkbox';
import Divider from '@mui/material/Divider';
import IconButton from '@mui/material/IconButton';
import InputAdornment from '@mui/material/InputAdornment';
import MenuItem from '@mui/material/MenuItem';
import Skeleton from '@mui/material/Skeleton';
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

function OptionHelp({ option }) {
  const parsed = parseHelpChoices(option.help, option.choices);
  if (!parsed) {
    const text = option.help || '';
    const blocks = text
      .split(/\n+/)
      .flatMap((line) => (line.length > 140 ? line.split(/(?<=\.)\s+(?=[A-Z])/) : [line]))
      .map((s) => s.trim())
      .filter(Boolean);
    if (blocks.length <= 1) return text;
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
                color: item.name === option.default ? 'md.primary' : 'md.onSurface',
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
function problem(option, value) {
  if (value == null) return null;
  if (/[#\n]/.test(value)) return 'Values cannot contain # or line breaks.';
  if (!isNumber(option)) return null;
  const n = Number(value);
  if (!value.trim() || !Number.isFinite(n)) return 'Enter a number.';
  if (option.kind === 'int' && !Number.isInteger(n)) return 'Enter a whole number.';
  if ((option.lo != null && n < option.lo) || (option.hi != null && n > option.hi)) return `Out of range ${range(option)}.`;
  return null;
}

const MODEL_DEFAULTS = {
  mistral5: {
    temperature: '0.6',
    'top-p': '1',
    'top-k': '0',
    'min-p': '0.005',
    'model-id': 'mistral-5-nano',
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

function Option({ id, option, value, changed, paths, arch, onChange, onBrowseLora }) {
  const [reveal, setReveal] = useState(false);
  const [selectOpen, setSelectOpen] = useState(false);
  const [cleared, setCleared] = useState(false);
  const def = effectiveDefault(option, arch);
  const unset = value == null;
  const isDefault = matchesDefault(option, value, def);
  const wide = option.kind === 'path' || option.kind === 'path_or_off';
  const error = problem(option, value);
  const mark = changed && (unset ? 'resets to default' : 'changed');
  const label = mark ? `${option.name} · ${mark}` : option.name;
  const limits = isNumber(option) && range(option);

  const showReset = (!unset && !isDefault) || (cleared && !option.secret && !wide && def != null && def !== '');
  const tools = (
    <>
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
          <UndoRounded sx={{ fontSize: 18 }} />
        </IconButton>
      )}
      <Info label={`About ${option.name}`}>
        <OptionHelp option={option} />
        <Box sx={{ mt: 1, fontWeight: 600, overflowWrap: 'anywhere' }}>
          Default {def || 'empty'}
          {limits && `, range ${limits}`}
        </Box>
      </Info>
    </>
  );

  if (option.kind === 'onoff') {
    return (
      <Box
        sx={{
          display: 'flex',
          alignItems: 'center',
          gap: 0.5,
          minHeight: 40,
          py: 0.25,
          pl: 1.75,
          pr: 0.75,
          borderRadius: '8px',
          border: changed ? 2 : 1,
          borderColor: changed ? 'md.primary' : 'md.outline',
          '&:hover': { borderColor: changed ? 'md.primary' : 'md.onSurface' },
        }}
      >
        <Typography
          component="span"
          variant="body2"
          id={`${id}-label`}
          title={option.name}
          sx={{ flex: 1, minWidth: 0, overflowWrap: 'anywhere', fontWeight: changed ? 700 : 400, color: changed ? 'md.primary' : 'inherit' }}
        >
          {label}
        </Typography>
        {tools}
        <Switch
          checked={(value ?? option.default) === 'on'}
          onChange={(e) => onChange(e.target.checked ? 'on' : 'off')}
          slotProps={{ input: { id, role: 'switch', 'aria-labelledby': `${id}-label` } }}
          sx={{ ml: 0.5 }}
        />
      </Box>
    );
  }

  if (option.name === 'mtp-vocab-filter') {
    const selected = parseVocabFilter(value ?? option.default);
    const allSelected = selected.includes('all');
    return (
      <TextField
        select
        id={id}
        fullWidth
        label={label}
        value={selected}
        onChange={(e) => onChange(nextVocabFilter(selected, e.target.value))}
        sx={{
          '& .MuiSelect-select': {
            pr: '8px !important',
            fontFamily: mono,
            fontSize: '0.875rem',
            color: unset ? 'md.onSurfaceVariant' : 'inherit',
          },
          '& .MuiSelect-select ~ .MuiInputAdornment-root': {
            position: 'static',
            transform: 'none',
            right: 'auto',
          },
          ...(changed && {
            '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
            '& .MuiInputLabel-root': { color: 'md.primary', fontWeight: 700 },
            '& .MuiOutlinedInput-notchedOutline legend': { fontWeight: 700 },
          }),
        }}
        slotProps={{
          inputLabel: { shrink: true },
          select: {
            multiple: true,
            open: selectOpen,
            onOpen: () => setSelectOpen(true),
            onClose: () => setSelectOpen(false),
            IconComponent: () => null,
            renderValue: (vals) => {
              const text = vals.join('+');
              return unset ? `${text} (default)` : text;
            },
          },
          input: {
            notched: true,
            sx: { pr: '6px !important' },
            endAdornment: (
              <InputAdornment position="end" sx={{ ml: 0.5 }}>
                <IconButton
                  size="small"
                  aria-label={`Open ${option.name} options`}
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
                {tools}
              </InputAdornment>
            ),
          },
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
    );
  }

  if (option.choices?.length > 0) {
    const choices = value != null && !option.choices.includes(value) ? [...option.choices, value] : option.choices;
    return (
      <TextField
        select
        id={id}
        fullWidth
        label={label}
        value={value ?? def}
        onChange={(e) => onChange(e.target.value)}
        sx={{
          '& .MuiSelect-select': {
            pr: '8px !important',
            color: unset ? 'md.onSurfaceVariant' : 'inherit',
          },
          '& .MuiSelect-select ~ .MuiInputAdornment-root': {
            position: 'static',
            transform: 'none',
            right: 'auto',
          },
          ...(changed && {
            '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
            '& .MuiInputLabel-root': { color: 'md.primary', fontWeight: 700 },
            '& .MuiOutlinedInput-notchedOutline legend': { fontWeight: 700 },
          }),
        }}
        slotProps={{
          inputLabel: { shrink: true },
          select: {
            open: selectOpen,
            onOpen: () => setSelectOpen(true),
            onClose: () => setSelectOpen(false),
            IconComponent: () => null,
          },
          input: {
            notched: true,
            sx: { pr: '6px !important' },
            endAdornment: (
              <InputAdornment position="end" sx={{ ml: 0.5 }}>
                <IconButton
                  size="small"
                  aria-label={`Open ${option.name} options`}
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
                {tools}
              </InputAdornment>
            ),
          },
        }}
      >
        {choices.map((c) => (
          <MenuItem key={c} value={c}>
            {c}
            {c === def ? ' (default)' : ''}
          </MenuItem>
        ))}
      </TextField>
    );
  }

  const pathOptions = wide ? (paths?.[option.name] ?? []) : [];
  if (wide && pathOptions.length > 0) {
    return (
      <Autocomplete
        id={id}
        freeSolo
        disableClearable
        openOnFocus
        options={pathOptions}
        value={value ?? ''}
        inputValue={value ?? ''}
        open={selectOpen}
        onOpen={() => setSelectOpen(true)}
        onClose={() => setSelectOpen(false)}
        onChange={(_, next) => onChange(next ?? '')}
        onInputChange={(_, next, reason) => {
          if (reason === 'input') onChange(next);
        }}
        filterOptions={(opts, state) => {
          const q = state.inputValue.trim().toLowerCase();
          if (!q || state.inputValue === (value ?? '')) return opts;
          return opts.filter((o) => o.toLowerCase().includes(q));
        }}
        renderOption={(props, opt) => (
          <Box component="li" {...props} key={opt} sx={{ fontFamily: mono, fontSize: '0.8125rem' }}>
            {opt}
          </Box>
        )}
        sx={{
          gridColumn: '1 / -1',
          '& .MuiOutlinedInput-root.MuiAutocomplete-inputRoot': { py: 0, pl: 0, pr: '6px !important' },
          '& .MuiOutlinedInput-root.MuiAutocomplete-inputRoot .MuiAutocomplete-input': { py: '8.5px', px: '14px' },
          ...(changed && !error && {
            '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
            '& .MuiInputLabel-root': { color: 'md.primary', fontWeight: 700 },
            '& .MuiOutlinedInput-notchedOutline legend': { fontWeight: 700 },
          }),
        }}
        renderInput={(params) => (
          <TextField
            {...params}
            fullWidth
            label={label}
            placeholder={option.default}
            error={Boolean(error)}
            helperText={error || undefined}
            autoComplete="off"
            slotProps={{
              inputLabel: { ...params.slotProps?.inputLabel, shrink: true },
              htmlInput: {
                ...params.slotProps?.htmlInput,
                spellCheck: false,
                style: { fontFamily: mono, fontSize: '0.8125rem' },
              },
              input: {
                ...params.slotProps?.input,
                notched: true,
                endAdornment: (
                  <InputAdornment position="end" sx={{ ml: 0.5 }}>
                    <IconButton
                      size="small"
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
                        sx={{ ml: 0.5, px: 1.25, minHeight: 28, height: 28, whiteSpace: 'nowrap', flexShrink: 0 }}
                      >
                        Browse
                      </Button>
                    )}
                    {tools}
                  </InputAdornment>
                ),
              },
            }}
          />
        )}
      />
    );
  }

  const editableDefault = !option.secret && !wide && def != null && def !== '';
  const displayedValue = cleared && value == null ? '' : (value ?? (editableDefault ? def : ''));
  return (
    <TextField
      id={id}
      fullWidth
      label={label}
      type={option.secret && !reveal ? 'password' : 'text'}
      value={displayedValue}
      placeholder={editableDefault ? undefined : def}
      onChange={(e) => {
        setCleared(e.target.value === '');
        onChange(e.target.value);
      }}
      error={Boolean(error)}
      helperText={error || undefined}
      autoComplete={option.secret ? 'new-password' : 'off'}
      sx={{
        gridColumn: wide ? '1 / -1' : 'auto',
        ...(wide && { '& input:not(:focus)': { textOverflow: 'ellipsis' } }),
        // An invalid value shows as an error only.
        ...(changed && !error && {
          '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
          '& .MuiInputLabel-root': { color: 'md.primary', fontWeight: 700 },
          '& .MuiOutlinedInput-notchedOutline legend': { fontWeight: 700 },
        }),
      }}
      slotProps={{
        inputLabel: { shrink: true },
        htmlInput: {
          spellCheck: false,
          inputMode: !isNumber(option) || option.lo < 0 ? 'text' : option.kind === 'int' ? 'numeric' : 'decimal',
          style: wide ? { fontFamily: mono, fontSize: '0.8125rem' } : { fontVariantNumeric: 'tabular-nums' },
        },
        input: {
          notched: true,
          sx: { pr: 0.75 },
          endAdornment: (
            <InputAdornment position="end" sx={{ ml: 0.5 }}>
              {option.secret && (
                <IconButton size="small" aria-label={reveal ? 'Hide value' : 'Show value'} onClick={() => setReveal(!reveal)} sx={{ width: 28, height: 28 }}>
                  {reveal ? <VisibilityOffRounded sx={{ fontSize: 18 }} /> : <VisibilityRounded sx={{ fontSize: 18 }} />}
                </IconButton>
              )}
              {option.name === 'lora' && onBrowseLora && (
                <Button
                  size="small"
                  variant="tonal"
                  onClick={onBrowseLora}
                  sx={{ mr: 0.5, px: 1.25, minHeight: 28, height: 28, whiteSpace: 'nowrap', flexShrink: 0 }}
                >
                  Browse
                </Button>
              )}
              {tools}
            </InputAdornment>
          ),
        },
      }}
    />
  );
}

// Doc headings carry a trailing aside, e.g. "(PLE)"; the rest of the title says it.
const shortTitle = (title) => title.replace(/\s*\([^)]*\)$/, '');

function Groups({ schema, group, changes, query, onPick }) {
  const changedIn = (g) => g.options.filter((o) => o.name in changes).length;
  return (
    <>
      <TextField
        select
        label="Group"
        value={group}
        onChange={(e) => onPick(e.target.value)}
        sx={{
          display: { xs: query ? 'none' : 'flex', lg: 'none' },
          '& .MuiSelect-select': { whiteSpace: 'normal' },
        }}
      >
        {schema.groups.map((g) => (
          <MenuItem key={g.title} value={g.title} sx={{ whiteSpace: 'normal' }}>
            {shortTitle(g.title)}
            {changedIn(g) > 0 && ` (${changedIn(g)} changed)`}
          </MenuItem>
        ))}
      </TextField>

      <Box
        component="nav"
        aria-label="Option groups"
        sx={{
          display: { xs: 'none', lg: 'flex' },
          flexDirection: 'column',
          gap: '2px',
          position: 'sticky',
          top: 16,
          alignSelf: 'start',
          p: 1,
          borderRadius: '18px',
          bgcolor: 'md.surfaceContainerLow',
          border: '1px solid',
          borderColor: 'md.outlineVariant',
        }}
      >
        {schema.groups.map((g) => {
          const selected = !query && g.title === group;
          return (
            <ButtonBase
              key={g.title}
              aria-current={selected ? 'true' : undefined}
              onClick={() => onPick(g.title)}
              sx={{
                justifyContent: 'space-between',
                gap: 1,
                minHeight: 40,
                px: 1.75,
                py: 0.75,
                borderRadius: '12px',
                textAlign: 'left',
                typography: 'button',
                color: 'md.onSurfaceVariant',
                position: 'relative',
                ...(selected && {
                  bgcolor: 'md.primaryContainer',
                  color: 'md.onPrimaryContainer',
                  fontWeight: 700,
                }),
              }}
            >
              {shortTitle(g.title)}
              {changedIn(g) > 0 && (
                <Box
                  component="span"
                  aria-label={`${changedIn(g)} changed`}
                  sx={{ flexShrink: 0, minWidth: 22, px: 0.75, borderRadius: '11px', textAlign: 'center', bgcolor: 'md.tertiaryContainer', color: 'md.onTertiaryContainer' }}
                >
                  {changedIn(g)}
                </Box>
              )}
            </ButtonBase>
          );
        })}
      </Box>
    </>
  );
}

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

function Editor({ name, visible, profile, env, onOpenPermissions, toolbar, schema, schemaError, paths, group, setGroup, query, setQuery, engine, offline, ask, notify, refresh, onAction, onDirty, onBrowseLora }) {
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

  // Without the checker there is no schema: show the file, read only.
  const mode = schemaError ? 'raw' : view;
  const edits = mode === 'form' ? Object.keys(changes).length : Number(text !== null && text !== doc?.text);
  const dirty = edits > 0;
  function permissionValue(key) {
    if (!doc) return undefined;
    const value = key in changes ? changes[key] : doc.values[key];
    return value ?? schema?.groups.flatMap((g) => g.options).find((o) => o.name === key)?.default;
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
  }

  function edit(option, value) {
    setFailure(null);
    setSavedSince(undefined);
    const next = value === '' ? null : value;
    const original = doc.values[option.name] ?? null;
    const same =
      next === original ||
      (original === null && (option.kind === 'onoff' || option.choices?.length > 0 || option.name === 'mtp-vocab-filter') && next === option.default);
    setChanges((current) => {
      const { [option.name]: _, ...rest } = current;
      return same ? rest : { ...rest, [option.name]: next };
    });
  }

  async function save() {
    setSaving(true);
    setFailure(null);
    const body =
      mode === 'form'
        ? { version: doc.version, set: Object.fromEntries(Object.entries(changes).map(([k, v]) => [k, v?.trim() || null])) }
        : { version: doc.version, text };
    try {
      setDoc(await api(profileUrl(name), { method: 'PUT', body }));
      discard();
      if (engine.profile === name && ['running', 'starting'].includes(engine.status)) setSavedSince(engine.since);
      else notify(`Saved ${name}`);
      refresh();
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

  // Offer a restart only while the engine process that predates the save is still the one running.
  const offerRestart =
    !dirty &&
    savedSince !== undefined &&
    savedSince === engine.since &&
    engine.profile === name &&
    !['starting', 'stopping'].includes(engine.status);

  if (!doc || (!schema && !schemaError)) {
    return (
      <Box hidden={!visible}>
        {loadError ? <Alert severity="error">{loadError}</Alert> : <Skeleton variant="rounded" height={360} />}
      </Box>
    );
  }

  // Reserve the same space in raw mode so the editor switch stays put when the toolbar wraps.
  const searchFlex = { xs: '1 1 100%', sm: '1 1 9rem', md: '1 1 11rem' };
  const needle = query.trim().toLowerCase();
  const activeWeights = 'weights' in changes ? changes.weights : doc.values.weights;
  const activeArch = (activeWeights && paths?.weights_arch?.[activeWeights]) || '';
  const hiddenOpts = HIDDEN_BY_ARCH[activeArch];
  const visibleGroups = !schema
    ? []
    : hiddenOpts
      ? schema.groups
          .map((g) => ({ ...g, options: g.options.filter((o) => !hiddenOpts.has(o.name)) }))
          .filter((g) => g.options.length)
      : schema.groups;
  const visibleSchema = schema ? { ...schema, groups: visibleGroups } : schema;
  const activeGroup = visibleGroups.find((g) => g.title === group) || visibleGroups[0];
  const effGroup = activeGroup ? activeGroup.title : '';
  const sections = !visibleSchema
    ? []
    : needle
      ? visibleGroups
          .map((g) => ({ ...g, options: g.options.filter((o) => `${o.name} ${o.help}`.toLowerCase().includes(needle)) }))
          .filter((g) => g.options.length)
      : [activeGroup].filter(Boolean);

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
                label="Search options"
                value={query}
                onChange={setQuery}
                sx={{
                  flex: searchFlex,
                  minWidth: 0,
                  order: { xs: 1, sm: 0 },
                  '@media (min-width: 600px) and (max-width: 679px)': {
                    pl: 1, fontSize: '0.875rem', '& > svg': { mr: 0.5 },
                  },
                }}
              />
            ) : (
              <Box sx={{ flex: searchFlex, display: { xs: 'none', sm: 'block' } }} />
            )}
            <ToggleButtonGroup
              disabled={saving || switchingRam}
              exclusive
              value={mode}
              onChange={(_, next) => switchMode(next)}
              aria-label="Editor"
              sx={{
                display: 'inline-grid',
                gridTemplateColumns: 'repeat(2, 1fr)',
                '& .MuiToggleButton-root': { px: { xs: 'clamp(7px, 10vw - 25px, 16px)', sm: 1.25, md: 2 }, height: 40, whiteSpace: 'nowrap' },
              }}
            >
              <ToggleButton value="form">Form</ToggleButton>
              <ToggleButton value="raw">Raw text</ToggleButton>
            </ToggleButtonGroup>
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
            minHeight: 160,
            resize: 'none',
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
        <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', lg: '248px minmax(0, 1fr)' }, gap: 2 }}>
          <Groups
            schema={visibleSchema}
            group={effGroup}
            changes={changes}
            query={needle}
            onPick={(title) => {
              setQuery('');
              setGroup(title);
            }}
          />
          <Box
            inert={saving || switchingRam}
            sx={{
              minWidth: 0,
              // Leave the focused control above the sticky actions when tabbing.
              '& :is(input, button, [role="combobox"])': { scrollMarginBottom: failure ? 'calc(20dvh + 12rem)' : '6.5rem' },
            }}
          >
            {!sections.length && <Empty icon={SearchOffRounded} title="No matching options" />}
            {sections.map((section) => (
              <Box component="section" key={section.title} aria-label={section.title} sx={{ '& + &': { mt: 2 } }}>
                {/* Without a search the group picker already names the section. */}
                {needle && (
                  <Typography variant="h6" component="h3" sx={{ mb: 1, px: 0.5 }}>
                    {shortTitle(section.title)}
                  </Typography>
                )}
                <Box
                  sx={[
                    cardSurface('neutral'),
                    {
                      display: 'grid',
                      gridTemplateColumns: { xs: 'minmax(0, 1fr)', md: 'repeat(2, minmax(0, 1fr))' },
                      alignItems: 'start',
                      columnGap: 1.5,
                      rowGap: 2,
                      '& .MuiOutlinedInput-root': { minHeight: 40 },
                      p: { xs: 1.75, sm: 2.25 },
                      pt: { xs: 2.25, sm: 2.5 },
                      borderRadius: '20px',
                    },
                  ]}
                >
                  {section.options.map((option) => {
                    const changed = option.name in changes;
                    return (
                      <Option
                        key={option.name}
                        id={`${name}--${option.name}`}
                        option={option}
                        changed={changed}
                        paths={paths}
                        arch={activeArch}
                        value={changed ? changes[option.name] : doc.values[option.name]}
                        onChange={(value) => edit(option, value)}
                        onBrowseLora={option.name === 'lora' ? () => onBrowseLora({
                          arch: activeArch,
                          profileName: name,
                          weightsPath: weightsPath || '',
                          modelId: ('model-id' in changes ? changes['model-id'] : doc.values['model-id']) || '',
                          currentValue: option.name in changes ? changes[option.name] : doc.values[option.name],
                          apply: (val) => edit(option, val),
                        }) : undefined}
                      />
                    );
                  })}
                </Box>
              </Box>
            ))}
          </Box>
        </Box>
      )}

      {(dirty || failure || offerRestart) && (
        <Box sx={{ position: mode === 'raw' ? 'static' : 'sticky', bottom: { xs: 'calc(76px + env(safe-area-inset-bottom))', sm: 16 }, zIndex: 2, mt: 2 }}>
          <Box
            sx={{
              maxWidth: 720,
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
              {/* Narrow enough that Discard and Save stay on this row on a phone. */}
              <Typography variant="subtitle2" sx={{ flex: '1 1 7rem', px: 1, overflowWrap: 'anywhere' }}>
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
                    onClick={() => {
                      setSavedSince(undefined);
                      onAction('restart');
                    }}
                  >
                    Restart engine
                  </Button>
                </>
              ) : (
                <>
                  <Button variant="text" disabled={!dirty || saving} onClick={discard}>
                    Discard
                  </Button>
                  <Button variant="contained" loading={saving} disabled={!dirty || offline || switchingRam || Boolean(schemaError)} onClick={save}>
                    Save
                  </Button>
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
  const [group, setGroup] = useState('');
  const [query, setQuery] = useState('');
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
    <section aria-labelledby="settings-heading" style={{ display: active ? 'flex' : 'none', flexDirection: 'column', flex: 1 }}>
      <Typography id="settings-heading" component="h2" sx={srOnly}>
        Settings
      </Typography>
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: { xs: 1, sm: 1.5 }, mb: 1.5 }}>
        {current && (
          <TextField
            select
            label="Profile"
            value={current}
            onChange={(e) => onSelect(e.target.value)}
            // The closed field shows the name alone; the menu marks active and unsaved.
            slotProps={{ select: { renderValue: (name) => name } }}
            sx={{
              flex: { xs: '1 1 9rem', sm: '1 1 12rem', md: '0 0 auto' },
              minWidth: { md: 248 },
              maxWidth: { md: 360 },
              '& .MuiInputLabel-root': { pointerEvents: 'none' },
              '& .MuiOutlinedInput-root': { minHeight: 48, borderRadius: '12px' },
              '& .MuiOutlinedInput-root .MuiSelect-select': {
                display: 'flex', alignItems: 'center', boxSizing: 'border-box', minHeight: 48,
                pl: 1.5, pr: 4, py: 0.5, lineHeight: 1.25, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis',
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
        <Box
          sx={{
            display: 'flex', flexWrap: 'wrap', gap: 1, ml: { lg: 'auto' }, width: { xs: '100%', lg: 'auto' },
            '& .MuiButton-root': {
              minHeight: { xs: 44, md: 48 }, height: 'auto', py: 0.75, borderRadius: '10px',
              flex: { xs: '1 0 auto', lg: 'none' }, px: { xs: 1, md: 1.75 }, whiteSpace: 'nowrap',
            },
            '@media (max-width: 699px)': { '& .MuiButton-startIcon': { display: 'none' } },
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
              {/* The mobile header already has a Repeat setup button. */}
              <Button
                size="small"
                variant="text"
                startIcon={<RestartAltRounded />}
                onClick={() => onOpenSetup(0)}
                sx={{ display: { xs: 'none', sm: 'inline-flex' } }}
              >
                Repeat setup
              </Button>
            </>
          )}
        </Box>
        <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 2.5, width: '100%' }}>
          <AutostartSetting />
          <UpdateSetting />
        </Box>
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
            group={group}
            setGroup={setGroup}
            query={query}
            setQuery={setQuery}
            engine={data.engine}
            offline={offline}
            onDirty={(n, value) => setEditors((d) => ({ ...d, [n]: value }))}
            onBrowseLora={(payload) => setLoraDialog(payload)}
          />
        ))}
      <PermissionsDialog
        open={permsOpen}
        onClose={() => setPermsOpen(false)}
        env={data?.env}
        weightsPath={editors[current]?.weightsPath ?? data?.profiles.find((p) => p.name === current)?.weights}
        cacheDir={editors[current]?.cacheDir}
        promptCache={editors[current]?.promptCache}
        issues={data?.profiles.find((p) => p.name === current)?.path_issues}
      />
      <LoraBrowser
        open={Boolean(loraDialog)}
        onClose={() => setLoraDialog(null)}
        arch={loraDialog?.arch}
        profileName={loraDialog?.profileName}
        weightsPath={loraDialog?.weightsPath}
        modelId={loraDialog?.modelId}
        currentValue={loraDialog?.currentValue}
        onSelect={(val) => loraDialog?.apply(val)}
        onPathsChanged={() => setLocalPathsTick((t) => t + 1)}
      />
    </section>
  );
}

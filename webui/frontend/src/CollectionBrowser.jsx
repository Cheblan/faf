import AddRounded from '@mui/icons-material/AddRounded';
import CloseRounded from '@mui/icons-material/CloseRounded';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Chip from '@mui/material/Chip';
import IconButton from '@mui/material/IconButton';
import Link from '@mui/material/Link';
import MenuItem from '@mui/material/MenuItem';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import { useEffect, useRef, useState } from 'react';
import { cardSurface, mono } from './theme.jsx';
import { api, gib } from './util.js';

const hub = 'https://huggingface.co';
const defaultCollection = hub + '/collections/Cheblan/faf-quantizations';
const storageKey = 'faf.hf.collections.v1';
const repoId = /^[\w-]{1,96}\/[\w-][\w.-]{0,95}$/;

function formatSize(bytes) {
  if (!bytes) return '';
  if (bytes >= 2 ** 30) return gib(bytes);
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(1)}\u00a0MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)}\u00a0KiB`;
  return `${bytes}\u00a0B`;
}

function collectionPath(value) {
  const path = value.trim().split(/[?#]/, 1)[0];
  return /^https:\/\/(?:huggingface|hf)\.co\/collections\/([\w-]{1,96}\/[\w-][\w.-]{0,255})\/?$/i.exec(path)?.[1];
}

function loadSavedCollections() {
  try {
    const raw = JSON.parse(localStorage.getItem(storageKey) || '[]');
    if (Array.isArray(raw)) {
      const valid = raw.filter((u) => typeof u === 'string' && collectionPath(u));
      if (!valid.includes(defaultCollection)) return [defaultCollection, ...valid];
      return valid;
    }
  } catch {
    // ignore storage errors
  }
  return [defaultCollection];
}

function saveCollections(list) {
  try {
    localStorage.setItem(storageKey, JSON.stringify(list));
  } catch {
    // ignore storage errors
  }
}

function repositories(data) {
  if (!Array.isArray(data?.items)) throw new Error();
  const repos = new Set();
  for (const item of data.items) {
    if (item?.type !== 'model' || item.private) continue;
    const id = item.id;
    if (typeof id === 'string' && repoId.test(id) && !/\.\.|--|\.git$|[.-]$/.test(id)) repos.add(id);
  }
  return [...repos];
}

export default function CollectionBrowser({ mode = 'both', models, onClose, onSelectCustom, initialURL, initialDirect = '', updateMode = false, remember }) {
  const [collections, setCollections] = useState(loadSavedCollections);
  const [url, setUrl] = useState(initialURL ?? defaultCollection);
  const [direct, setDirect] = useState(initialDirect);
  const [result, setResult] = useState(null);
  const [inspected, setInspected] = useState(null);
  const [selectedWeights, setSelectedWeights] = useState('');
  const [inspectError, setInspectError] = useState('');
  const [inspecting, setInspecting] = useState(false);
  const request = useRef(null);
  const inspectSeq = useRef(0);
  const path = collectionPath(url);
  const catalog = new Map(models.map((m) => [m.repo, m]));
  const showCollections = mode === 'both' || mode === 'collections';
  const showDirect = mode === 'both' || mode === 'direct';
  useEffect(() => () => {
    request.current?.abort();
    inspectSeq.current += 1;
  }, []);

  function addCurrentCollection() {
    if (!path) return;
    const normalized = hub + '/collections/' + path;
    if (collections.includes(normalized)) return;
    const next = [...collections, normalized];
    setCollections(next);
    saveCollections(next);
  }

  function removeCollection(target) {
    if (target === defaultCollection) return;
    const next = collections.filter((u) => u !== target);
    setCollections(next);
    saveCollections(next);
    if (url === target) {
      setUrl(defaultCollection);
      setResult(null);
    }
  }

  async function load(event) {
    event?.preventDefault();
    if (!path || result?.loading) return;
    const normalized = hub + '/collections/' + path;
    remember(normalized);
    const controller = new AbortController();
    request.current = controller;
    setResult({ loading: true });
    setInspected(null);
    setInspectError('');
    try {
      const response = await fetch(hub + '/api/collections/' + path, {
        credentials: 'omit', referrerPolicy: 'no-referrer', redirect: 'error',
        signal: AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]),
      });
      if (!response.ok) throw new Error();
      const repos = repositories(await response.json());
      repos.sort((a, b) => Number(catalog.has(b)) - Number(catalog.has(a)));
      if (!controller.signal.aborted) setResult({ repos });
    } catch {
      if (!controller.signal.aborted) setResult({ error: true });
    }
  }

  async function inspect(params) {
    const seq = ++inspectSeq.current;
    setInspecting(true);
    setInspectError('');
    setInspected(null);
    try {
      const query = new URLSearchParams(params);
      const data = await api(`/api/downloads/inspect?${query.toString()}`);
      if (seq !== inspectSeq.current) return;
      setInspected(data);
      setSelectedWeights(data.selected || data.weights?.[0]?.name || '');
    } catch (e) {
      if (seq !== inspectSeq.current) return;
      setInspectError(e.message || 'Could not inspect Hugging Face repository.');
    } finally {
      if (seq === inspectSeq.current) setInspecting(false);
    }
  }

  function handleDirectSubmit(event) {
    event.preventDefault();
    const val = direct.trim();
    if (!val) return;
    if (/^https?:\/\//i.test(val)) {
      inspect({ url: val });
    } else {
      inspect({ repo: val });
    }
  }

  return (
    <Box
      onKeyDown={(event) => {
        if (event.key === 'Escape') {
          event.stopPropagation();
          onClose();
        }
      }}
      sx={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: 2, pt: 1, '& button': { minHeight: 40 } }}
    >
      {/* Saved collections switcher */}
      {showCollections && (
        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75, alignItems: 'center' }}>
          {collections.map((c) => {
            const label = collectionPath(c) || c;
            const active = c === url;
            return (
              <Chip
                key={c}
                size="small"
                label={label}
                color={active ? 'primary' : 'default'}
                variant={active ? 'filled' : 'outlined'}
                onClick={() => {
                  request.current?.abort();
                  inspectSeq.current += 1;
                  setInspecting(false);
                  setUrl(c);
                  setResult(null);
                  setInspected(null);
                  setInspectError('');
                }}
                onDelete={c === defaultCollection ? undefined : () => removeCollection(c)}
                deleteIcon={<CloseRounded />}
              />
            );
          })}
        </Box>
      )}

      {/* Collection loader */}
      {showCollections && (
        <Box component="form" onSubmit={load} sx={{ display: 'grid', gap: 1 }}>
          <TextField
            label="Collection URL"
            value={url}
            onChange={(event) => {
              request.current?.abort();
              setUrl(event.target.value);
              setResult(null);
            }}
            error={Boolean(url && !path)}
            helperText={path || 'Use https://huggingface.co/collections/owner/name'}
            slotProps={{ htmlInput: { inputMode: 'url', spellCheck: false, autoComplete: 'off' } }}
          />
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
            <Button type="submit" variant="tonal" size="small" disabled={!path} loading={result?.loading}>
              {result?.error ? 'Retry' : 'Load collection'}
            </Button>
            {path && !collections.includes(hub + '/collections/' + path) && (
              <Button size="small" startIcon={<AddRounded />} onClick={addCurrentCollection}>Save collection</Button>
            )}
            {path && <Link variant="body2" target="_blank" rel="noreferrer" href={hub + '/collections/' + path}>Open on HF</Link>}
          </Box>
        </Box>
      )}

      {/* Direct repo or Hugging Face file URL */}
      {showDirect && (
        <Box component="form" onSubmit={handleDirectSubmit} sx={{ display: 'grid', gap: 1, ...(showCollections && { pt: 1, borderTop: '1px solid', borderColor: 'md.outlineVariant' }) }}>
          <TextField
            label="Direct repo or Hugging Face URL"
            placeholder="owner/repo or https://huggingface.co/.../resolve/main/weights.faf"
            value={direct}
            onChange={(e) => setDirect(e.target.value)}
            helperText="Downloads any compatible public .faf pack (no hardcoded SHA-256 pins)."
            slotProps={{ htmlInput: { spellCheck: false, autoComplete: 'off' } }}
          />
          <Box>
            <Button type="submit" variant="outlined" size="small" disabled={!direct.trim()} loading={inspecting}>
              Inspect files
            </Button>
          </Box>
        </Box>
      )}

      {inspectError && <Typography role="alert" color="error" variant="body2">{inspectError}</Typography>}

      {inspected && (
        <Box sx={[cardSurface('neutral'), { p: 1.75, borderRadius: '16px', display: 'grid', gap: 1.25 }]}>
          <Typography variant="subtitle2" color="text.primary">{inspected.repo}</Typography>
          <TextField
            select
            size="small"
            label="Weights pack"
            value={selectedWeights}
            onChange={(e) => setSelectedWeights(e.target.value)}
          >
            {(inspected.weights ?? []).map((w) => (
              <MenuItem key={w.name} value={w.name}>
                <Box component="span" sx={{ fontFamily: mono, fontSize: 12 }}>{w.name}</Box>
                {w.size ? ` · ${formatSize(w.size)}` : ''}
              </MenuItem>
            ))}
          </TextField>
          {inspected.companions?.length > 0 && (
            <Typography variant="caption" color="text.secondary">
              Companions: {inspected.companions.map((c) => c.name).join(', ')}
            </Typography>
          )}
          <Box sx={{ display: 'flex', gap: 1, justifyContent: 'flex-end', alignItems: 'center' }}>
            {updateMode && (
              <Typography variant="caption" color="warning.main" sx={{ mr: 'auto' }}>
                Existing files will be verified and replaced.
              </Typography>
            )}
            <Button size="small" onClick={() => setInspected(null)}>Dismiss</Button>
            <Button
              size="small"
              variant="contained"
              color={updateMode ? 'warning' : 'primary'}
              onClick={() => onSelectCustom({ repo: inspected.repo, weights: selectedWeights, revision: inspected.revision })}
            >
              {updateMode ? 'Update & replace pack' : 'Download pack'}
            </Button>
          </Box>
        </Box>
      )}

      {showCollections && result?.error && (
        <Typography role="alert" color="error" variant="body2">
          Could not load this collection. Check the URL, your network connection, or whether browser CORS access to Hugging Face is blocked.
        </Typography>
      )}
      {showCollections && result?.repos && (
        <>
          <Typography role="status" variant="body2">
            {!result.repos.length ? 'No public models in this collection.'
              : `${result.repos.length} model(s) found. Select any public .faf repository to inspect or download.`}
          </Typography>
          <Box component="ul" sx={{ listStyle: 'none', p: 0, m: 0 }}>
            {result.repos.map((repo) => {
              const model = catalog.get(repo);
              return (
                <Box component="li" key={repo} sx={{ display: 'flex', alignItems: 'center', gap: 1, py: 0.5,
                  '& + li': { borderTop: '1px solid', borderColor: 'md.outlineVariant' } }}>
                  <Link variant="body2" sx={{ flex: 1, minWidth: 0, display: 'flex', alignItems: 'center', minHeight: 40 }} href={hub + '/' + repo} target="_blank" rel="noreferrer">{repo}</Link>
                  {model ? (
                    <Button size="small" aria-label={`Select ${model.name}`} onClick={() => onClose(model.id)}>Select</Button>
                  ) : (
                    <Button size="small" disabled={inspecting} onClick={() => inspect({ repo })}>Inspect</Button>
                  )}
                </Box>
              );
            })}
          </Box>
        </>
      )}
    </Box>
  );
}

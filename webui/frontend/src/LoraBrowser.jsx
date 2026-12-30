import CheckCircleOutlineRounded from '@mui/icons-material/CheckCircleOutlineRounded';
import CloseRounded from '@mui/icons-material/CloseRounded';
import DeleteOutlineRounded from '@mui/icons-material/DeleteOutlineRounded';
import DownloadRounded from '@mui/icons-material/DownloadRounded';
import ErrorOutlineRounded from '@mui/icons-material/ErrorOutlineRounded';
import OpenInNewRounded from '@mui/icons-material/OpenInNewRounded';
import SearchRounded from '@mui/icons-material/SearchRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Checkbox from '@mui/material/Checkbox';
import Chip from '@mui/material/Chip';
import CircularProgress from '@mui/material/CircularProgress';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import FormControlLabel from '@mui/material/FormControlLabel';
import IconButton from '@mui/material/IconButton';
import LinearProgress from '@mui/material/LinearProgress';
import Link from '@mui/material/Link';
import MenuItem from '@mui/material/MenuItem';
import Tab from '@mui/material/Tab';
import Tabs from '@mui/material/Tabs';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import { useEffect, useRef, useState } from 'react';
import { cardSurface, mono } from './theme.jsx';
import { api, gib, usePoll } from './util.js';

function formatBytes(bytes) {
  if (!bytes) return '0 B';
  if (bytes >= 2 ** 30) return gib(bytes);
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(1)}\u00a0MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)}\u00a0KiB`;
  return `${bytes}\u00a0B`;
}

function formatCount(n) {
  if (!n) return '0';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function RateBadge({ rateLimit }) {
  if (!rateLimit || (rateLimit.remaining == null && !rateLimit.limited)) return null;
  const label = rateLimit.limited
    ? `HF API cooldown${rateLimit.reset_seconds ? ` · ${rateLimit.reset_seconds}s` : ''}`
    : `HF API: ${rateLimit.remaining}${rateLimit.quota ? `/${rateLimit.quota}` : ''} left`;
  return (
    <Chip
      size="small"
      variant="outlined"
      color={rateLimit.limited ? 'warning' : 'default'}
      label={label}
      sx={{ fontFamily: mono, fontSize: '0.72rem' }}
    />
  );
}

function InspectDetails({ info }) {
  if (!info) return null;
  const targets = info.target_modules?.length
    ? info.target_modules.length > 6
      ? `${info.target_modules.slice(0, 6).join(', ')} (+${info.target_modules.length - 6} more)`
      : info.target_modules.join(', ')
    : 'none';
  return (
    <Box
      sx={{
        mt: 1,
        p: 1.25,
        borderRadius: '10px',
        bgcolor: 'md.surfaceContainerLow',
        border: '1px solid',
        borderColor: info.compatible ? 'md.outlineVariant' : 'error.main',
        display: 'grid',
        gap: 0.5,
      }}
    >
      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75, alignItems: 'center' }}>
        <Chip
          size="small"
          icon={info.compatible ? <CheckCircleOutlineRounded /> : <ErrorOutlineRounded />}
          color={info.compatible ? 'success' : 'error'}
          label={info.compatible ? 'Compatible' : 'Incompatible'}
        />
        {info.rank > 0 && <Chip size="small" variant="outlined" label={`r=${info.rank}`} />}
        {info.alpha > 0 && <Chip size="small" variant="outlined" label={`alpha=${info.alpha}`} />}
        {info.use_rslora && <Chip size="small" variant="outlined" label="rsLoRA" />}
        {info.bias && <Chip size="small" variant="outlined" label={`bias=${info.bias}`} />}
        {info.cached && <Chip size="small" variant="outlined" label="cached" />}
      </Box>
      {info.base_model && (
        <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono }}>
          base: {info.base_model}
        </Typography>
      )}
      <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, overflowWrap: 'anywhere' }}>
        targets ({info.target_kind || 'list'}): {targets}
      </Typography>
      {info.reasons?.length > 0 && (
        <Typography variant="caption" color="error">
          {info.reasons.join(' · ')}
        </Typography>
      )}
    </Box>
  );
}

export default function LoraBrowser({ open, onClose, arch, profileName, weightsPath, modelId, currentValue, onSelect, onPathsChanged }) {
  const [tab, setTab] = useState(0);
  const [local, setLocal] = useState(null);
  const [localErr, setLocalErr] = useState('');
  const [rateLimit, setRateLimit] = useState(null);
  const autoSearchedRef = useRef('');

  const [baseRepo, setBaseRepo] = useState('');
  const [query, setQuery] = useState('');
  const [sortBy, setSortBy] = useState('downloads');
  const [includeDeriv, setIncludeDeriv] = useState(false);
  const [showZeroDL, setShowZeroDL] = useState(false);
  const [searchBusy, setSearchBusy] = useState(false);
  const [searchErr, setSearchErr] = useState('');
  const [searchRes, setSearchRes] = useState(null);

  const [directRepo, setDirectRepo] = useState('');
  const [directInfo, setDirectInfo] = useState(null);
  const [directErr, setDirectErr] = useState('');
  const [directBusy, setDirectBusy] = useState(false);

  const [inspections, setInspections] = useState({});
  const [inspectBusy, setInspectBusy] = useState({});
  const [inspectErrs, setInspectErrs] = useState({});
  const [selectedSubs, setSelectedSubs] = useState({});
  const [dlErr, setDlErr] = useState('');
  const [delBusy, setDelBusy] = useState('');
  const defaultsApplied = useRef('');

  const job = local?.job;
  const downloading = job?.state === 'downloading';
  const prevState = useRef('');

  async function loadLocal() {
    try {
      const params = new URLSearchParams();
      if (arch) params.set('arch', arch);
      if (profileName) params.set('profile', profileName);
      if (weightsPath) params.set('weights', weightsPath);
      if (modelId) params.set('model_id', modelId);
      const qs = params.toString() ? `?${params.toString()}` : '';
      const data = await api(`/api/loras${qs}`);
      setLocal(data);
      setLocalErr('');
      if (data.rate_limit) setRateLimit(data.rate_limit);
      const key = `${data.resolved_arch || arch || ''}|${profileName || ''}|${weightsPath || ''}`;
      if (data.defaults && defaultsApplied.current !== key) {
        defaultsApplied.current = key;
        setBaseRepo(data.defaults.base || '');
        setQuery(data.defaults.query || '');
        setSearchRes(null);
        setSearchErr('');
      }
      if (prevState.current === 'downloading' && data.job?.state && data.job.state !== 'downloading') {
        if (data.job.state === 'complete') {
          onPathsChanged?.();
          setSearchRes((prev) => {
            if (!prev?.items) return prev;
            return {
              ...prev,
              items: prev.items.map((it) =>
                it.id === data.job.repo && (it.subfolder || '') === (data.job.subfolder || '')
                  ? { ...it, installed: true, local_path: data.job.path }
                  : it,
              ),
            };
          });
        }
      }
      prevState.current = data.job?.state || '';
    } catch (e) {
      setLocalErr(e.message || 'Could not load local LoRAs.');
    }
  }

  useEffect(() => {
    if (!open) return;
    loadLocal();
  }, [open, arch, profileName, weightsPath, modelId]);

  useEffect(() => {
    if (!open || tab !== 1 || searchBusy) return;
    const base = local?.defaults?.base?.trim() || '';
    const q = local?.defaults?.query?.trim() || '';
    if (!base && !q) return;
    const key = `${local?.resolved_arch || ''}|${base}|${q}`;
    if (autoSearchedRef.current === key) return;
    autoSearchedRef.current = key;
    runSearch(undefined, base, q);
  }, [open, tab, local?.resolved_arch, local?.defaults?.base, local?.defaults?.query]);

  usePoll(loadLocal, 700, open && downloading, job?.id || '');

  async function runSearch(e, overrideBase, overrideQuery) {
    e?.preventDefault();
    if (searchBusy) return;
    const b = (overrideBase ?? baseRepo).trim();
    const q = (overrideQuery ?? query).trim();
    if (!b && !q) {
      setSearchErr('Enter a base model repo or a search query.');
      return;
    }
    setSearchBusy(true);
    setSearchErr('');
    try {
      const params = new URLSearchParams({
        sort: sortBy,
        limit: '50',
      });
      if (b) params.set('base', b);
      if (q) params.set('q', q);
      if (includeDeriv) params.set('derivatives', '1');
      const res = await api(`/api/loras/search?${params.toString()}`);
      setSearchRes(res);
      if (res.rate_limit) setRateLimit(res.rate_limit);
    } catch (err) {
      setSearchErr(err.message || 'Search failed.');
    } finally {
      setSearchBusy(false);
    }
  }

  async function inspectOne(repo, subfolder = '') {
    const key = `${repo}|${subfolder}`;
    setInspectBusy((m) => ({ ...m, [key]: true }));
    setInspectErrs((m) => ({ ...m, [key]: '' }));
    try {
      const qs = new URLSearchParams({ repo });
      if (subfolder) qs.set('subfolder', subfolder);
      const res = await api(`/api/loras/inspect?${qs.toString()}`);
      setInspections((m) => ({ ...m, [key]: res }));
      if (res.rate_limit) setRateLimit(res.rate_limit);
    } catch (err) {
      setInspectErrs((m) => ({ ...m, [key]: err.message || 'Inspect failed.' }));
    } finally {
      setInspectBusy((m) => ({ ...m, [key]: false }));
    }
  }

  async function inspectDirect(e) {
    e?.preventDefault();
    const val = directRepo.trim();
    if (!val) return;
    setDirectBusy(true);
    setDirectErr('');
    setDirectInfo(null);
    try {
      const res = await api(`/api/loras/inspect?repo=${encodeURIComponent(val)}`);
      setDirectInfo(res);
      if (res.rate_limit) setRateLimit(res.rate_limit);
    } catch (err) {
      setDirectErr(err.message || 'Inspect failed.');
    } finally {
      setDirectBusy(false);
    }
  }

  async function startDownload(repo, revision = '', subfolder = '') {
    setDlErr('');
    try {
      const next = await api('/api/loras/download', {
        method: 'POST',
        body: { repo, revision, subfolder },
      });
      setLocal(next);
      prevState.current = next.job?.state || 'downloading';
    } catch (err) {
      setDlErr(err.message || 'Could not start download.');
    }
  }

  async function cancelDownload() {
    try {
      const next = await api('/api/loras/download/cancel', { method: 'POST', body: {} });
      setLocal(next);
    } catch (err) {
      setDlErr(err.message || 'Could not cancel download.');
    }
  }

  async function deleteLora(entry) {
    if (!entry.deletable || delBusy) return;
    setDelBusy(entry.dir);
    setLocalErr('');
    try {
      await api(`/api/loras/${encodeURIComponent(entry.dir)}`, { method: 'DELETE' });
      if (currentValue === entry.path) onSelect('off');
      onPathsChanged?.();
      await loadLocal();
    } catch (err) {
      setLocalErr(err.message || 'Could not delete LoRA.');
    } finally {
      setDelBusy('');
    }
  }

  function pickPath(path) {
    onSelect(path);
    onClose();
  }

  const percent = downloading && job.total > 0 ? Math.min(100, Math.floor((100 * job.bytes) / job.total)) : null;

  return (
    <Dialog open={open} onClose={onClose} maxWidth="md" fullWidth scroll="paper">
      <DialogTitle sx={{ display: 'flex', alignItems: 'center', gap: 1.25, px: 3, py: 2 }}>
        <Box sx={{ flex: 1, minWidth: 0, display: 'flex', alignItems: 'center', gap: 1 }}>
          <Typography variant="h6" component="span" sx={{ lineHeight: 1.2 }}>LoRA Adapters</Typography>
          {(local?.resolved_arch || arch) && (
            <Chip size="small" variant="outlined" label={local?.resolved_arch || arch} sx={{ fontFamily: mono, fontSize: '0.72rem' }} />
          )}
        </Box>
        <RateBadge rateLimit={rateLimit} />
        <IconButton aria-label="Close" onClick={onClose} size="small" sx={{ mr: -0.5 }}>
          <CloseRounded />
        </IconButton>
      </DialogTitle>

      <Tabs
        value={tab}
        onChange={(_, v) => setTab(v)}
        sx={{ px: 3, borderTop: 1, borderBottom: 1, borderColor: 'divider', minHeight: 44 }}
      >
        <Tab label={`Installed (${local?.items?.length ?? 0})`} sx={{ minHeight: 44 }} />
        <Tab label="Browse Hugging Face" sx={{ minHeight: 44 }} />
      </Tabs>

      <DialogContent sx={{ px: 3, py: 2.5 }}>
        <Box sx={{ display: 'grid', gap: 2 }}>
        {/* Active / last download banner */}
        {job?.state && (
          <Box sx={[cardSurface('neutral'), { p: 1.5, borderRadius: '14px', display: 'grid', gap: 0.75 }]}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
              <Typography variant="subtitle2" sx={{ flex: 1, fontFamily: mono, overflowWrap: 'anywhere' }}>
                {job.repo}
                {job.state === 'downloading' && ` · ${job.phase || 'downloading'}`}
                {job.state === 'complete' && ' · ready'}
                {job.state === 'cancelled' && ' · cancelled'}
                {job.state === 'failed' && ' · failed'}
              </Typography>
              {job.state === 'downloading' && (
                <Button size="small" color="warning" onClick={cancelDownload}>Cancel</Button>
              )}
              {job.state === 'complete' && job.path && (
                <Button size="small" variant="contained" onClick={() => pickPath(job.path)}>Use in profile</Button>
              )}
            </Box>
            {job.state === 'downloading' && (
              <>
                <LinearProgress variant={percent != null ? 'determinate' : 'indeterminate'} value={percent ?? 0} />
                <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono }}>
                  {job.file}: {formatBytes(job.bytes)}{job.total > 0 ? ` / ${formatBytes(job.total)} (${percent}%)` : ''}
                </Typography>
              </>
            )}
            {job.state === 'failed' && job.error && (
              <Typography variant="caption" color="error">{job.error}</Typography>
            )}
          </Box>
        )}

        {dlErr && <Alert severity="error">{dlErr}</Alert>}

        {tab === 0 && (
          <Box sx={{ display: 'grid', gap: 1.25 }}>
            {localErr && <Alert severity="error">{localErr}</Alert>}
            {local?.managed_root && (
              <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, overflowWrap: 'anywhere' }}>
                Downloads folder: {local.managed_root}
                {local.hf_token_set ? ' · HF_TOKEN configured' : ''}
              </Typography>
            )}
            {!local?.items?.length && (
              <Box sx={[cardSurface('neutral'), { p: 3, textAlign: 'center', borderRadius: '14px' }]}>
                <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
                  No local LoRA adapters found yet.
                </Typography>
                <Button variant="tonal" size="small" onClick={() => setTab(1)}>Browse Hugging Face</Button>
              </Box>
            )}
            {local?.items?.map((entry) => {
              const selected = currentValue === entry.path;
              return (
                <Box
                  key={entry.path}
                  sx={[
                    cardSurface('neutral'),
                    {
                      p: 1.5,
                      borderRadius: '14px',
                      border: selected ? 2 : 1,
                      borderColor: selected ? 'md.primary' : 'md.outlineVariant',
                      display: 'grid',
                      gap: 0.75,
                    },
                  ]}
                >
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
                    <Typography variant="subtitle2" sx={{ flex: 1, minWidth: 160, fontFamily: mono, overflowWrap: 'anywhere' }}>
                      {entry.name}
                    </Typography>
                    <Button
                      size="small"
                      variant={selected ? 'outlined' : 'contained'}
                      onClick={() => pickPath(entry.path)}
                    >
                      {selected ? 'Selected' : 'Use'}
                    </Button>
                    {entry.deletable && (
                      <IconButton
                        size="small"
                        aria-label={`Delete ${entry.name}`}
                        disabled={delBusy === entry.dir || entry.in_use?.length > 0}
                        title={entry.in_use?.length ? `Referenced by ${entry.in_use.join(', ')}` : 'Delete downloaded LoRA'}
                        onClick={() => deleteLora(entry)}
                      >
                        {delBusy === entry.dir ? <CircularProgress size={16} /> : <DeleteOutlineRounded fontSize="small" />}
                      </IconButton>
                    )}
                  </Box>
                  <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75, alignItems: 'center' }}>
                    <Chip
                      size="small"
                      color={entry.compatible ? 'success' : 'error'}
                      variant="outlined"
                      label={entry.compatible ? 'Compatible' : 'Incompatible'}
                    />
                    {entry.rank > 0 && <Chip size="small" variant="outlined" label={`r=${entry.rank}`} />}
                    {entry.alpha > 0 && <Chip size="small" variant="outlined" label={`alpha=${entry.alpha}`} />}
                    <Chip size="small" variant="outlined" label={formatBytes(entry.size_bytes)} />
                    <Chip size="small" variant="outlined" label={entry.managed ? 'managed' : 'external'} />
                  </Box>
                  <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, overflowWrap: 'anywhere' }}>
                    {entry.path}
                  </Typography>
                  {entry.base_model && (
                    <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono }}>
                      base: {entry.base_model}
                    </Typography>
                  )}
                  {entry.reasons?.length > 0 && (
                    <Typography variant="caption" color="error">
                      {entry.reasons.join(' · ')}
                    </Typography>
                  )}
                </Box>
              );
            })}
          </Box>
        )}

        {tab === 1 && (
          <Box sx={{ display: 'grid', gap: 1.5 }}>
            <Typography variant="caption" color="text.secondary">
              Only repos containing both <code>adapter_config.json</code> and <code>adapter_model.safetensors</code> (root or subfolder) are shown — checked in 1 HF API call (2 with derivatives, 10 min cache).
            </Typography>

            {/* Structured HF search */}
            <Box
              component="form"
              onSubmit={runSearch}
              sx={[cardSurface('neutral'), { p: 1.75, pt: 2.5, borderRadius: '14px', display: 'grid', gap: 1.25 }]}
            >
              <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', sm: '1.2fr 1fr 140px' }, gap: 1.25, alignItems: 'center', '& .MuiOutlinedInput-root': { minHeight: 40 } }}>
                <TextField
                  size="small"
                  label="Base model repo"
                  placeholder="Qwen/Qwen4-35B-A3B"
                  value={baseRepo}
                  onChange={(e) => setBaseRepo(e.target.value)}
                  slotProps={{
                    inputLabel: { shrink: true },
                    input: { notched: true },
                    htmlInput: { spellCheck: false, autoComplete: 'off', style: { fontFamily: mono, fontSize: '0.8125rem' } },
                  }}
                />
                <TextField
                  size="small"
                  label="Search / derivative filter"
                  placeholder="Qwen4-35B-A3B"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  slotProps={{
                    inputLabel: { shrink: true },
                    input: { notched: true },
                    htmlInput: { spellCheck: false, autoComplete: 'off' },
                  }}
                />
                <TextField
                  select
                  size="small"
                  label="Sort"
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value)}
                  slotProps={{
                    inputLabel: { shrink: true },
                    input: { notched: true },
                  }}
                >
                  <MenuItem value="downloads">Downloads</MenuItem>
                  <MenuItem value="likes">Likes</MenuItem>
                  <MenuItem value="lastModified">Recent</MenuItem>
                </TextField>
              </Box>
              <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1.5 }}>
                <FormControlLabel
                  control={<Checkbox size="small" checked={includeDeriv} onChange={(e) => setIncludeDeriv(e.target.checked)} />}
                  label={<Typography variant="body2">Include derivatives (+1 req)</Typography>}
                />
                <FormControlLabel
                  control={<Checkbox size="small" checked={showZeroDL} onChange={(e) => setShowZeroDL(e.target.checked)} />}
                  label={<Typography variant="body2">Show 0-download repos</Typography>}
                />
                <Box sx={{ flex: 1 }} />
                <Button type="submit" variant="contained" startIcon={<SearchRounded />} loading={searchBusy}>
                  Search HF
                </Button>
              </Box>
            </Box>

            {searchErr && <Alert severity="error">{searchErr}</Alert>}
            {searchRes?.warning && <Alert severity="warning">{searchRes.warning}</Alert>}

            {searchRes && (() => {
              const allItems = searchRes.items || [];
              const visibleItems = showZeroDL ? allItems : allItems.filter((it) => (it.downloads || 0) > 0);
              const hiddenZero = allItems.length - visibleItems.length;
              return (
              <Box sx={{ display: 'grid', gap: 1 }}>
                <Typography variant="caption" color="text.secondary">
                  {visibleItems.length} result{visibleItems.length === 1 ? '' : 's'}
                  {hiddenZero > 0 ? ` (${hiddenZero} with 0 dl hidden)` : ''}
                  {searchRes.cached ? ' · served from cache (0 API calls)' : ` · ${searchRes.requests_used} API call${searchRes.requests_used === 1 ? '' : 's'}`}
                </Typography>
                {visibleItems.length === 0 && (
                  <Typography variant="body2" color="text.secondary">
                    {hiddenZero > 0
                      ? 'All matching repos have 0 downloads. Enable "Show 0-download repos" to inspect them.'
                      : 'No matching PEFT LoRA repositories found. Try enabling "Include derivatives".'}
                  </Typography>
                )}
                {visibleItems.map((item) => {
                  const hasMultiSub = item.subfolders?.length > 1;
                  const sub = hasMultiSub && item.id in selectedSubs ? selectedSubs[item.id] : (item.subfolder || '');
                  const key = `${item.id}|${sub}`;
                  const info = inspections[key];
                  const isBusy = Boolean(inspectBusy[key]);
                  const iErr = inspectErrs[key];
                  const localMatch = local?.items?.find((e) => e.repo === item.id && (e.subfolder || '') === sub);
                  const isInstalled = hasMultiSub ? Boolean(localMatch) : (item.installed && (item.subfolder || '') === sub) || Boolean(localMatch);
                  const installedPath = localMatch?.path || item.local_path;
                  return (
                    <Box key={item.id} sx={[cardSurface('neutral'), { p: 1.5, borderRadius: '14px' }]}>
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
                        <Box sx={{ flex: 1, minWidth: 200 }}>
                          <Link
                            href={sub ? `https://huggingface.co/${item.id}/tree/main/${sub}` : `https://huggingface.co/${item.id}`}
                            target="_blank"
                            rel="noreferrer"
                            underline="hover"
                            sx={{ fontFamily: mono, fontSize: '0.85rem', fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 0.4, overflowWrap: 'anywhere' }}
                          >
                            {item.id}
                            <OpenInNewRounded sx={{ fontSize: 14 }} />
                          </Link>
                          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75, mt: 0.4, alignItems: 'center' }}>
                            <Typography variant="caption" color="text.secondary">
                              {formatCount(item.downloads)} dl · {formatCount(item.likes)} likes
                            </Typography>
                            {hasMultiSub ? (
                              <TextField
                                select
                                size="small"
                                label="Subfolder"
                                value={sub}
                                onChange={(e) => setSelectedSubs((m) => ({ ...m, [item.id]: e.target.value }))}
                                slotProps={{
                                  inputLabel: { shrink: true },
                                  input: { notched: true },
                                }}
                                sx={{
                                  minWidth: 150,
                                  ml: 0.5,
                                  '& .MuiOutlinedInput-root': { height: 28, fontSize: '0.72rem', fontFamily: mono },
                                  '& .MuiSelect-select': { py: 0.25 },
                                }}
                              >
                                {item.subfolders.map((sf) => (
                                  <MenuItem key={sf || '__root__'} value={sf} sx={{ fontFamily: mono, fontSize: '0.78rem' }}>
                                    {sf ? `${sf}/` : 'root (/)'}
                                  </MenuItem>
                                ))}
                              </TextField>
                            ) : (
                              sub && <Chip size="small" variant="outlined" label={`dir: ${sub}/`} sx={{ fontFamily: mono, fontSize: '0.7rem' }} />
                            )}
                            {item.source === 'derivative' && <Chip size="small" variant="outlined" label="derivative" />}
                            {item.gated && <Chip size="small" color="warning" variant="outlined" label="gated" />}
                            {isInstalled && <Chip size="small" color="success" variant="outlined" label="installed" />}
                          </Box>
                          {item.base_model && (
                            <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, display: 'block', mt: 0.25 }}>
                              base: {item.base_model}
                            </Typography>
                          )}
                        </Box>
                        <Button size="small" variant="outlined" loading={isBusy} onClick={() => inspectOne(item.id, sub)}>
                          Check
                        </Button>
                        {isInstalled ? (
                          <Button size="small" variant="contained" onClick={() => pickPath(installedPath)}>
                            Use
                          </Button>
                        ) : (
                          <Button
                            size="small"
                            variant="contained"
                            startIcon={<DownloadRounded />}
                            disabled={downloading || (info && !info.compatible)}
                            onClick={() => startDownload(item.id, '', sub)}
                          >
                            Download
                          </Button>
                        )}
                      </Box>
                      {iErr && (
                        <Typography variant="caption" color="error" sx={{ display: 'block', mt: 0.75 }}>
                          {iErr}
                        </Typography>
                      )}
                      <InspectDetails info={info} />
                    </Box>
                  );
                })}
              </Box>
              );
            })()}

            {/* Direct repo / URL box */}
            <Box
              component="form"
              onSubmit={inspectDirect}
              sx={{ pt: 2.25, borderTop: '1px solid', borderColor: 'md.outlineVariant', display: 'grid', gap: 1, '& .MuiOutlinedInput-root': { minHeight: 40 } }}
            >
              <TextField
                size="small"
                label="Direct Hugging Face repo or URL"
                placeholder="owner/repo or https://huggingface.co/owner/repo"
                value={directRepo}
                onChange={(e) => setDirectRepo(e.target.value)}
                slotProps={{
                  inputLabel: { shrink: true },
                  input: { notched: true },
                  htmlInput: { spellCheck: false, autoComplete: 'off', style: { fontFamily: mono, fontSize: '0.8125rem' } },
                }}
              />
              <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
                <Button type="submit" size="small" variant="outlined" disabled={!directRepo.trim()} loading={directBusy}>
                  Check config
                </Button>
                <Button
                  size="small"
                  variant="contained"
                  startIcon={<DownloadRounded />}
                  disabled={!directRepo.trim() || downloading || (directInfo && !directInfo.compatible)}
                  onClick={() => startDownload(directRepo.trim(), directInfo?.revision || '', directInfo?.subfolder || '')}
                >
                  Download
                </Button>
                {directInfo?.installed && (
                  <Button size="small" variant="tonal" onClick={() => pickPath(directInfo.local_path)}>
                    Use installed
                  </Button>
                )}
              </Box>
              {directErr && <Typography variant="caption" color="error">{directErr}</Typography>}
              <InspectDetails info={directInfo} />
            </Box>
          </Box>
        )}
        </Box>
      </DialogContent>

      <DialogActions sx={{ px: 3, py: 2, borderTop: 1, borderColor: 'divider', alignItems: 'center' }}>
        {currentValue && currentValue !== 'off' && (
          <Button color="inherit" onClick={() => pickPath('off')} sx={{ mr: 'auto' }}>
            Disable LoRA (off)
          </Button>
        )}
        <Button onClick={onClose}>Close</Button>
      </DialogActions>
    </Dialog>
  );
}

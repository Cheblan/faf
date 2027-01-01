import CheckCircleOutlineRounded from '@mui/icons-material/CheckCircleOutlineRounded';
import CloseRounded from '@mui/icons-material/CloseRounded';
import DeleteOutlineRounded from '@mui/icons-material/DeleteOutlineRounded';
import DownloadRounded from '@mui/icons-material/DownloadRounded';
import ErrorOutlineRounded from '@mui/icons-material/ErrorOutlineRounded';
import ExpandMoreRounded from '@mui/icons-material/ExpandMoreRounded';
import OpenInNewRounded from '@mui/icons-material/OpenInNewRounded';
import RefreshRounded from '@mui/icons-material/RefreshRounded';
import SearchRounded from '@mui/icons-material/SearchRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Checkbox from '@mui/material/Checkbox';
import Chip from '@mui/material/Chip';
import CircularProgress from '@mui/material/CircularProgress';
import Collapse from '@mui/material/Collapse';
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
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import useMediaQuery from '@mui/material/useMediaQuery';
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

function formatPlural(n, singular, plural) {
  const num = Number(n) || 0;
  return `${formatCount(num)} ${num === 1 ? singular : plural}`;
}

function mergeLocal(prev, next) {
  if (!prev) return next;
  const hasDefaults = next?.defaults && (next.defaults.base || next.defaults.query);
  return {
    ...prev,
    ...next,
    resolved_arch: next?.resolved_arch || prev.resolved_arch || '',
    defaults: hasDefaults ? next.defaults : prev.defaults,
    arch_map: next?.arch_map || prev.arch_map,
  };
}

function RateFooter({ rateLimit, searchRes }) {
  const hasRate = rateLimit && (rateLimit.remaining != null || rateLimit.limited);
  const hasSearchMeta = Boolean(searchRes);
  if (!hasRate && !hasSearchMeta) return null;

  const rateText = hasRate
    ? rateLimit.limited
      ? `Rate limited${rateLimit.reset_seconds ? ` (${rateLimit.reset_seconds}s reset)` : ''}`
      : `HF API ${rateLimit.remaining}${rateLimit.quota ? `/${rateLimit.quota}` : ''} remaining`
    : '';
  const cacheText = hasSearchMeta
    ? searchRes.cached
      ? 'Cached result (0 API calls)'
      : `${searchRes.requests_used} API ${searchRes.requests_used === 1 ? 'call' : 'calls'}`
    : '';

  const tooltip = [cacheText, rateText].filter(Boolean).join(' · ');
  return (
    <Tooltip title={tooltip} placement="top">
      <Typography
        variant="caption"
        color={rateLimit?.limited ? 'warning.main' : 'text.secondary'}
        sx={{
          fontSize: '0.7rem',
          fontFamily: mono,
          opacity: 0.85,
          overflow: 'hidden',
          textOverflow: 'ellipsis',
          whiteSpace: 'nowrap',
        }}
      >
        {[cacheText, rateText].filter(Boolean).join(' · ')}
      </Typography>
    </Tooltip>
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
        <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, overflowWrap: 'anywhere' }}>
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

function inferLoraArch(entry) {
  const hint = `${entry?.base_model || ''} ${entry?.name || ''} ${entry?.path || ''}`.toLowerCase();
  if (hint.includes('mistral5') || hint.includes('nemochonk')) return 'mistral5';
  if (hint.includes('qwen3.8') || hint.includes('qwen38') || hint.includes('flash-next') || hint.includes('qwen4exp')) return 'qwen4exp';
  if (hint.includes('qwen4') || hint.includes('qwen4moe') || hint.includes('35b-a3b')) return 'qwen4moe';
  return '';
}

function sameRepo(a, b) {
  return String(a || '').toLowerCase() === String(b || '').toLowerCase();
}

export default function LoraBrowser({ open, onClose, arch, profileName, weightsPath, modelId, currentValue, onSelect, onPathsChanged }) {
  const isMobile = useMediaQuery((theme) => theme.breakpoints.down('sm'));
  const [tab, setTab] = useState(0);
  const [local, setLocal] = useState(null);
  const [localErr, setLocalErr] = useState('');
  const [rateLimit, setRateLimit] = useState(null);
  const [rateUpdatedAt, setRateUpdatedAt] = useState(0);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const autoSearchedRef = useRef('');
  const directReqId = useRef(0);
  const localReqId = useRef(0);
  const contentRef = useRef(null);

  function updateRateLimit(next) {
    if (!next) return;
    const now = Date.now();
    setRateLimit(next);
    setRateUpdatedAt(now);
    setNowMs(now);
  }

  const [baseRepo, setBaseRepo] = useState('');
  const [query, setQuery] = useState('');
  const [sortBy, setSortBy] = useState('downloads');
  const [includeDeriv, setIncludeDeriv] = useState(false);
  const [showZeroDL, setShowZeroDL] = useState(false);
  const [filtersOpenMobile, setFiltersOpenMobile] = useState(false);
  const [searchBusy, setSearchBusy] = useState(false);
  const [searchErr, setSearchErr] = useState('');
  const [searchRes, setSearchRes] = useState(null);
  const [searchedBase, setSearchedBase] = useState('');

  const [directRepo, setDirectRepo] = useState('');
  const [directInfo, setDirectInfo] = useState(null);
  const [directErr, setDirectErr] = useState('');
  const [directBusy, setDirectBusy] = useState(false);

  const [inspections, setInspections] = useState({});
  const [inspectBusy, setInspectBusy] = useState({});
  const [inspectErrs, setInspectErrs] = useState({});
  const [selectedSubs, setSelectedSubs] = useState({});
  const [dlErr, setDlErr] = useState('');
  const [dlBusy, setDlBusy] = useState(false);
  const dlBusyRef = useRef(false);
  const [delBusy, setDelBusy] = useState('');
  const [updBusy, setUpdBusy] = useState(false);
  const [updMap, setUpdMap] = useState({});
  const [updErr, setUpdErr] = useState('');
  const [updSummary, setUpdSummary] = useState('');
  const defaultsApplied = useRef('');
  const userEditedSearchRef = useRef(false);
  const userSearchedRef = useRef(false);

  const job = local?.job;
  const downloading = job?.state === 'downloading';
  const prevState = useRef('');
  const lastClearedJobRef = useRef(null);
  const updMapRef = useRef(updMap);
  updMapRef.current = updMap;

  function buildContextQs() {
    const params = new URLSearchParams();
    if (arch) params.set('arch', arch);
    if (profileName) params.set('profile', profileName);
    if (weightsPath) params.set('weights', weightsPath);
    if (modelId) params.set('model_id', modelId);
    const s = params.toString();
    return s ? `?${s}` : '';
  }

  function applyCompletedJob(nextJob) {
    if (!nextJob || nextJob.state !== 'complete') return;
    onPathsChanged?.(nextJob);
    setSearchRes((prev) => {
      if (!prev?.items) return prev;
      return {
        ...prev,
        items: prev.items.map((it) =>
          sameRepo(it.id, nextJob.repo) && (it.subfolder || '') === (nextJob.subfolder || '')
            ? { ...it, installed: true, local_path: nextJob.path }
            : it,
        ),
      };
    });
    setDirectInfo((prev) =>
      prev && sameRepo(prev.repo, nextJob.repo) && (prev.subfolder || '') === (nextJob.subfolder || '')
        ? { ...prev, installed: true, local_path: nextJob.path }
        : prev,
    );
  }

  async function loadLocal() {
    const reqId = ++localReqId.current;
    try {
      const data = await api(`/api/loras${buildContextQs()}`);
      if (reqId !== localReqId.current) return;
      setLocal((prev) => mergeLocal(prev, data));
      setLocalErr('');
      if (data.rate_limit) updateRateLimit(data.rate_limit);
      const key = `${data.resolved_arch || arch || ''}|${profileName || ''}|${weightsPath || ''}`;
      if (data.defaults && defaultsApplied.current !== key) {
        defaultsApplied.current = key;
        if (!userEditedSearchRef.current && !userSearchedRef.current) {
          setBaseRepo(data.defaults.base || '');
          setQuery(data.defaults.query || '');
          setSearchRes(null);
          setSearchErr('');
        }
      }
      const finishedNow = prevState.current === 'downloading' && data.job?.state && data.job.state !== 'downloading';
      // Seed lastClearedJobRef on initial load so a stale completed job does not wipe fresh update checks.
      if (lastClearedJobRef.current === null && !finishedNow) {
        lastClearedJobRef.current = data.job?.state === 'complete' ? (data.job.finished_at || 0) : 0;
      }
      const completedUnseen = data.job?.state === 'complete' && data.job.path && data.job.finished_at && data.job.finished_at !== lastClearedJobRef.current;
      if (finishedNow) {
        applyCompletedJob(data.job);
      } else if (data.job?.state === 'complete' && data.job.path) {
        // Also notify parent if a download finished while the dialog was closed.
        onPathsChanged?.(data.job);
      }
      if ((finishedNow && data.job.state === 'complete' && data.job.path) || completedUnseen) {
        if (data.job.finished_at) lastClearedJobRef.current = data.job.finished_at;
        const curMap = updMapRef.current;
        if (curMap[data.job.path]) {
          const next = { ...curMap };
          delete next[data.job.path];
          setUpdMap(next);
          setUpdSummary(summarizeUpdates(Object.values(next)));
        }
      }
      prevState.current = data.job?.state || '';
    } catch (e) {
      if (reqId !== localReqId.current) return;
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
    if (autoSearchedRef.current === key || userSearchedRef.current || userEditedSearchRef.current) return;
    if (searchRes) {
      autoSearchedRef.current = key;
      return;
    }
    autoSearchedRef.current = key;
    runSearch(undefined, base, q);
  }, [open, tab, local?.resolved_arch, local?.defaults?.base, local?.defaults?.query]);

  useEffect(() => {
    if (dlErr && contentRef.current) {
      contentRef.current.scrollTo({ top: 0, behavior: 'smooth' });
    }
  }, [dlErr]);

  const rawReset = Number(rateLimit?.reset_seconds) || 0;
  const elapsedSec = rateUpdatedAt ? Math.max(0, Math.floor((nowMs - rateUpdatedAt) / 1000)) : 0;
  const remainingReset = rateLimit?.limited && rawReset > 0 ? Math.max(0, rawReset - elapsedSec) : 0;
  const countdownActive = Boolean(open && rateLimit?.limited && remainingReset > 0);

  useEffect(() => {
    if (!countdownActive) return undefined;
    const id = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(id);
  }, [countdownActive]);

  const displayRateLimit =
    rateLimit?.limited && rawReset > 0
      ? remainingReset === 0
        ? { ...rateLimit, limited: false, remaining: null, reset_seconds: null }
        : { ...rateLimit, reset_seconds: remainingReset }
      : rateLimit;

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
    const defBase = local?.defaults?.base?.trim() || '';
    const defQ = local?.defaults?.query?.trim() || '';
    if (e) {
      userSearchedRef.current = true;
      if (defBase || defQ) {
        autoSearchedRef.current = `${local?.resolved_arch || ''}|${defBase}|${defQ}`;
      }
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
      setSearchedBase(b);
      if (res.rate_limit) updateRateLimit(res.rate_limit);
    } catch (err) {
      if (err.status === 429) loadLocal();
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
      if (res.rate_limit) updateRateLimit(res.rate_limit);
    } catch (err) {
      if (err.status === 429) loadLocal();
      setInspectErrs((m) => ({ ...m, [key]: err.message || 'Inspect failed.' }));
    } finally {
      setInspectBusy((m) => ({ ...m, [key]: false }));
    }
  }

  async function inspectDirect(e) {
    e?.preventDefault();
    if (directBusy) return;
    const val = directRepo.trim();
    if (!val) return;
    const reqId = ++directReqId.current;
    setDirectBusy(true);
    setDirectErr('');
    setDirectInfo(null);
    try {
      const res = await api(`/api/loras/inspect?repo=${encodeURIComponent(val)}`);
      if (reqId !== directReqId.current) return;
      setDirectInfo(res);
      if (res.rate_limit) updateRateLimit(res.rate_limit);
    } catch (err) {
      if (reqId !== directReqId.current) return;
      if (err.status === 429) loadLocal();
      setDirectErr(err.message || 'Inspect failed.');
    } finally {
      if (reqId === directReqId.current) setDirectBusy(false);
    }
  }

  function summarizeUpdates(items) {
    if (!items.length) return '';
    let avail = 0;
    let failed = 0;
    for (const it of items) {
      if (it.update_available) avail++;
      if (it.error) failed++;
    }
    if (avail > 0) return `${avail} update${avail === 1 ? '' : 's'} available${failed ? ` (${failed} failed)` : ''}.`;
    if (failed > 0) return `Checked ${items.length}; ${failed} failed.`;
    return `All ${items.length} tracked LoRA${items.length === 1 ? ' is' : 's are'} up to date.`;
  }

  async function checkUpdates() {
    if (updBusy) return;
    setUpdBusy(true);
    setUpdErr('');
    setUpdSummary('');
    try {
      const res = await api('/api/loras/check-updates', { method: 'POST', body: {} });
      const items = res.items || [];
      const next = {};
      for (const it of items) {
        next[it.path] = it;
      }
      setUpdMap(next);
      if (res.rate_limit) updateRateLimit(res.rate_limit);
      setUpdSummary(items.length === 0 ? 'No Hugging Face-tracked LoRAs to check.' : summarizeUpdates(items));
    } catch (err) {
      setUpdErr(err.message || 'Update check failed.');
    } finally {
      setUpdBusy(false);
    }
  }

  async function startDownload(repo, revision = '', subfolder = '', dir = '') {
    if (dlBusyRef.current) return;
    dlBusyRef.current = true;
    setDlBusy(true);
    setDlErr('');
    try {
      const next = await api(`/api/loras/download${buildContextQs()}`, {
        method: 'POST',
        body: { repo, revision, subfolder, ...(dir ? { dir } : {}) },
      });
      localReqId.current++;
      setLocal((prev) => mergeLocal(prev, next));
      if (next.job?.state === 'complete') applyCompletedJob(next.job);
      prevState.current = next.job?.state || 'downloading';
    } catch (err) {
      if (err.status === 429) loadLocal();
      setDlErr(err.message || 'Could not start download.');
    } finally {
      dlBusyRef.current = false;
      setDlBusy(false);
    }
  }

  async function cancelDownload() {
    try {
      const next = await api(`/api/loras/download/cancel${buildContextQs()}`, { method: 'POST', body: {} });
      localReqId.current++;
      setLocal((prev) => mergeLocal(prev, next));
      if (next.job?.state === 'complete') applyCompletedJob(next.job);
      prevState.current = next.job?.state || '';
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
      setLocal((prev) =>
        prev?.items
          ? { ...prev, items: prev.items.filter((e) => e.path !== entry.path && e.dir !== entry.dir) }
          : prev,
      );
      setSearchRes((prev) => {
        if (!prev?.items) return prev;
        const entrySub = entry.subfolder || '';
        return {
          ...prev,
          items: prev.items.map((it) => {
            const matchPath = Boolean(entry.path && it.local_path === entry.path);
            const matchRepoSub = Boolean(entry.repo && sameRepo(it.id, entry.repo) && (it.subfolder || '') === entrySub);
            return matchPath || matchRepoSub ? { ...it, installed: false, local_path: undefined } : it;
          }),
        };
      });
      setDirectInfo((prev) =>
        prev && entry.path && prev.local_path === entry.path
          ? { ...prev, installed: false, local_path: undefined }
          : prev,
      );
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
  const resolvedArch = local?.resolved_arch || arch;

  return (
    <Dialog open={open} onClose={onClose} maxWidth="md" fullWidth scroll="paper">
      <DialogTitle
        sx={{
          display: 'flex',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 1,
          px: { xs: 2, sm: 3 },
          py: 1.75,
        }}
      >
        <Box sx={{ flex: 1, minWidth: 0, display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 1 }}>
          <Typography variant="h6" component="span" sx={{ lineHeight: 1.2, whiteSpace: 'nowrap' }}>
            LoRA Adapters
          </Typography>
          {resolvedArch && (
            <Chip size="small" variant="outlined" label={resolvedArch} sx={{ fontFamily: mono, fontSize: '0.72rem' }} />
          )}
        </Box>
        <IconButton aria-label="Close" onClick={onClose} size="small" sx={{ mr: -0.5, flexShrink: 0 }}>
          <CloseRounded />
        </IconButton>
      </DialogTitle>

      <Tabs
        value={tab}
        onChange={(_, v) => setTab(v)}
        sx={{ px: { xs: 2, sm: 3 }, borderTop: 1, borderBottom: 1, borderColor: 'divider', minHeight: 44 }}
      >
        <Tab label={local ? `Installed (${local.items?.length ?? 0})` : 'Installed'} sx={{ minHeight: 44 }} />
        <Tab label="Browse Hugging Face" sx={{ minHeight: 44 }} />
      </Tabs>

      <DialogContent ref={contentRef} sx={{ px: { xs: 2, sm: 3 }, py: 2.25 }}>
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

          {dlErr && <Alert severity="error" onClose={() => setDlErr('')}>{dlErr}</Alert>}
          {localErr && <Alert severity="error" onClose={() => setLocalErr('')}>{localErr}</Alert>}

          {tab === 0 && (
            <Box sx={{ display: 'grid', gap: 1.25 }}>
              {local?.managed_root && (
                <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
                  <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, overflowWrap: 'anywhere', flex: 1, minWidth: 180 }}>
                    Downloads folder: {local.managed_root}
                    {local.hf_token_set ? ' · HF_TOKEN configured' : ''}
                  </Typography>
                  {Boolean(local?.items?.some((it) => it.repo)) && (
                    <Button
                      size="small"
                      variant="outlined"
                      startIcon={updBusy ? <CircularProgress size={14} /> : <RefreshRounded fontSize="small" />}
                      disabled={updBusy || downloading || rateLimit?.limited}
                      onClick={checkUpdates}
                    >
                      {updBusy ? 'Checking…' : 'Check updates'}
                    </Button>
                  )}
                </Box>
              )}
              {updErr && <Alert severity="error" onClose={() => setUpdErr('')}>{updErr}</Alert>}
              {updSummary && (
                <Alert
                  severity={Object.values(updMap).some((u) => u.update_available) ? 'warning' : 'info'}
                  onClose={() => setUpdSummary('')}
                >
                  {updSummary}
                </Alert>
              )}
              {local === null && !localErr && (
                <Box sx={[cardSurface('neutral'), { p: 3, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 1.25, borderRadius: '14px' }]}>
                  <CircularProgress size={18} />
                  <Typography variant="body2" color="text.secondary">
                    Loading local LoRA adapters…
                  </Typography>
                </Box>
              )}
              {local !== null && !local.items?.length && !localErr && (
                <Box sx={[cardSurface('neutral'), { p: 3, textAlign: 'center', borderRadius: '14px' }]}>
                  <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
                    No local LoRA adapters found yet.
                  </Typography>
                  <Button variant="tonal" size="small" onClick={() => setTab(1)}>Browse Hugging Face</Button>
                </Box>
              )}
              {(() => {
                const targetArch = String(local?.resolved_arch || arch || '').trim().toLowerCase();
                const items = [...(local?.items || [])].sort((a, b) => {
                  const aArch = inferLoraArch(a);
                  const bArch = inferLoraArch(b);
                  const aMis = targetArch && aArch && aArch !== targetArch ? 1 : 0;
                  const bMis = targetArch && bArch && bArch !== targetArch ? 1 : 0;
                  return aMis - bMis;
                });
                return items.map((entry) => {
                  const selected = currentValue === entry.path;
                  const entryArch = inferLoraArch(entry);
                  const archMismatch = Boolean(targetArch && entryArch && entryArch !== targetArch);
                  const upd = updMap[entry.path];
                  const shortLocalSha = entry.commit_sha ? entry.commit_sha.slice(0, 7) : '';
                  const shortRemoteSha = upd?.latest_sha ? upd.latest_sha.slice(0, 7) : '';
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
                          opacity: archMismatch && !selected ? 0.72 : 1,
                          display: 'grid',
                          gap: 0.75,
                        },
                      ]}
                    >
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
                        <Typography variant="subtitle2" sx={{ flex: 1, minWidth: 160, fontFamily: mono, overflowWrap: 'anywhere' }}>
                          {entry.name}
                        </Typography>
                        {upd?.update_available && entry.managed && (
                          <Tooltip title={entry.in_use?.length ? `Stop engine (${entry.in_use.join(', ')}) before updating` : `Download latest from ${upd.track_ref || 'main'}`}>
                            <span>
                              <Button
                                size="small"
                                variant="contained"
                                color="warning"
                                startIcon={<DownloadRounded fontSize="small" />}
                                disabled={dlBusy || downloading || entry.in_use?.length > 0}
                                onClick={() => startDownload(entry.repo, upd.track_ref || 'main', entry.subfolder || '', entry.dir)}
                              >
                                Update
                              </Button>
                            </span>
                          </Tooltip>
                        )}
                        <Button
                          size="small"
                          variant={selected || archMismatch ? 'outlined' : 'contained'}
                          color={archMismatch && !selected ? 'warning' : 'primary'}
                          onClick={() => pickPath(entry.path)}
                        >
                          {selected ? 'Selected' : archMismatch ? 'Use anyway' : 'Use'}
                        </Button>
                      {entry.deletable && (
                        <Tooltip title={entry.in_use?.length ? `Referenced by ${entry.in_use.join(', ')}` : 'Delete downloaded LoRA'}>
                          <span>
                            <IconButton
                              size="small"
                              aria-label={`Delete ${entry.name}`}
                              disabled={delBusy === entry.dir || entry.in_use?.length > 0}
                              onClick={() => deleteLora(entry)}
                            >
                              {delBusy === entry.dir ? <CircularProgress size={16} /> : <DeleteOutlineRounded fontSize="small" />}
                            </IconButton>
                          </span>
                        </Tooltip>
                      )}
                    </Box>
                    <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75, alignItems: 'center' }}>
                      <Chip
                        size="small"
                        color={!entry.compatible ? 'error' : archMismatch ? 'warning' : 'success'}
                        variant="outlined"
                        label={
                          !entry.compatible
                            ? 'Incompatible'
                            : archMismatch
                              ? `For ${entryArch} (not ${targetArch})`
                              : 'Compatible'
                        }
                      />
                      {entry.rank > 0 && <Chip size="small" variant="outlined" label={`r=${entry.rank}`} />}
                      {entry.alpha > 0 && <Chip size="small" variant="outlined" label={`alpha=${entry.alpha}`} />}
                      <Chip size="small" variant="outlined" label={formatBytes(entry.size_bytes)} />
                      <Chip size="small" variant="outlined" label={entry.managed ? 'managed' : 'external'} />
                      {shortLocalSha && <Chip size="small" variant="outlined" label={`sha ${shortLocalSha}`} sx={{ fontFamily: mono }} />}
                      {upd?.update_available && (
                        <Chip
                          size="small"
                          color="warning"
                          label={`Update available${shortRemoteSha && shortRemoteSha !== shortLocalSha ? ` (${shortRemoteSha})` : ''}`}
                        />
                      )}
                      {upd?.unverified && !upd?.update_available && !upd?.error && (
                        <Tooltip title={upd.note || 'Non-LFS file matched size only.'}>
                          <Chip size="small" color="info" variant="outlined" label="Unverified" />
                        </Tooltip>
                      )}
                      {upd && !upd.update_available && !upd.unverified && !upd.error && (
                        <Chip size="small" color="success" variant="outlined" label="Up to date" />
                      )}
                      {upd?.error && (
                        <Tooltip title={upd.error}>
                          <Chip size="small" color="error" variant="outlined" label="Check failed" />
                        </Tooltip>
                      )}
                    </Box>
                    {upd?.update_available && upd.changed_files?.length > 0 && (
                      <Typography variant="caption" color="warning.main" sx={{ fontFamily: mono }}>
                        Changed: {upd.changed_files.join(', ')}
                      </Typography>
                    )}
                    <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, overflowWrap: 'anywhere' }}>
                      {entry.path}
                    </Typography>
                    {entry.base_model && (
                      <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, overflowWrap: 'anywhere' }}>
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
                });
              })()}
            </Box>
          )}

          {tab === 1 && (
            <Box sx={{ display: 'grid', gap: 1.5 }}>
              <Typography variant="caption" color="text.secondary">
                Shows repos containing both <code>adapter_config.json</code> and <code>adapter_model.safetensors</code>. Default search runs once when opening this tab (results cached 10 min); change filters and click Search HF to run a new search.
              </Typography>

              {/* Structured HF search */}
              <Box
                component="form"
                onSubmit={runSearch}
                sx={[cardSurface('neutral'), { p: 1.75, borderRadius: '14px', display: 'grid', gap: 1.25 }]}
              >
                {(() => {
                  const baseField = (
                    <TextField
                      size="small"
                      label="Base model repo"
                      placeholder="Qwen/Qwen4-35B-A3B"
                      value={baseRepo}
                      onChange={(e) => {
                        userEditedSearchRef.current = true;
                        setBaseRepo(e.target.value);
                      }}
                      slotProps={{
                        inputLabel: { shrink: true },
                        input: { notched: true },
                        htmlInput: { spellCheck: false, autoComplete: 'off', style: { fontFamily: mono, fontSize: '0.8125rem' } },
                      }}
                    />
                  );
                  const queryField = (
                    <TextField
                      size="small"
                      label="Search / derivative filter"
                      placeholder="Qwen4-35B-A3B"
                      value={query}
                      onChange={(e) => {
                        userEditedSearchRef.current = true;
                        setQuery(e.target.value);
                      }}
                      slotProps={{
                        inputLabel: { shrink: true },
                        input: { notched: true },
                        htmlInput: { spellCheck: false, autoComplete: 'off' },
                      }}
                    />
                  );
                  const sortField = (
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
                  );
                  const derivToggle = (
                    <FormControlLabel
                      control={<Checkbox size="small" checked={includeDeriv} onChange={(e) => setIncludeDeriv(e.target.checked)} />}
                      label={<Typography variant="body2">Include derivatives</Typography>}
                    />
                  );
                  const zeroDlToggle = (
                    <FormControlLabel
                      control={<Checkbox size="small" checked={showZeroDL} onChange={(e) => setShowZeroDL(e.target.checked)} />}
                      label={<Typography variant="body2">Show 0-download repos</Typography>}
                    />
                  );
                  const searchBtn = (
                    <Button type="submit" size={isMobile ? 'small' : 'medium'} variant="contained" startIcon={<SearchRounded />} loading={searchBusy}>
                      Search HF
                    </Button>
                  );

                  if (isMobile) {
                    return (
                      <>
                        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                          <Button
                            size="small"
                            variant="text"
                            aria-expanded={filtersOpenMobile}
                            onClick={() => setFiltersOpenMobile((v) => !v)}
                            endIcon={
                              <ExpandMoreRounded
                                sx={{
                                  fontSize: 18,
                                  transform: filtersOpenMobile ? 'rotate(180deg)' : 'none',
                                  transition: 'transform 150ms',
                                }}
                              />
                            }
                            sx={{ px: 0.75 }}
                          >
                            {filtersOpenMobile ? 'Hide filters' : 'Search filters'}
                          </Button>
                          <Box sx={{ flex: 1 }} />
                          {searchBtn}
                        </Box>
                        <Collapse in={filtersOpenMobile}>
                          <Box sx={{ display: 'grid', gap: 1.25, pt: 1, '& .MuiOutlinedInput-root': { minHeight: 40 } }}>
                            {baseField}
                            {queryField}
                            {sortField}
                            <Box sx={{ display: 'grid', gap: 0.25 }}>
                              {derivToggle}
                              {zeroDlToggle}
                            </Box>
                          </Box>
                        </Collapse>
                      </>
                    );
                  }

                  return (
                    <Box sx={{ display: 'grid', gap: 1.25, pt: 0.5 }}>
                      <Box sx={{ display: 'grid', gridTemplateColumns: { sm: '1fr 1.1fr 120px', md: '1.2fr 1fr 140px' }, gap: 1.25, alignItems: 'center', '& .MuiOutlinedInput-root': { minHeight: 40 } }}>
                        {baseField}
                        {queryField}
                        {sortField}
                      </Box>
                      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1.5 }}>
                        {derivToggle}
                        {zeroDlToggle}
                        <Box sx={{ flex: 1 }} />
                        {searchBtn}
                      </Box>
                    </Box>
                  );
                })()}
              </Box>

              {searchErr && <Alert severity="error">{searchErr}</Alert>}
              {searchRes?.warning && <Alert severity="warning">{searchRes.warning}</Alert>}

              {searchRes && (() => {
                const allItems = searchRes.items || [];
                const visibleItems = showZeroDL ? allItems : allItems.filter((it) => (it.downloads || 0) > 0);
                const hiddenZero = allItems.length - visibleItems.length;
                const displayBase = searchedBase.trim();
                return (
                  <Box sx={{ display: 'grid', gap: 1 }}>
                    <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1, justifyContent: 'space-between' }}>
                      <Typography variant="caption" color="text.secondary">
                        {visibleItems.length} {visibleItems.length === 1 ? 'result' : 'results'}
                        {hiddenZero > 0 ? ` (${hiddenZero} with 0 downloads hidden)` : ''}
                      </Typography>
                      {displayBase && (
                        <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, overflowWrap: 'anywhere' }}>
                          Base: {displayBase}
                        </Typography>
                      )}
                    </Box>

                    {visibleItems.length === 0 && (
                      <Typography variant="body2" color="text.secondary">
                        {hiddenZero > 0
                          ? 'All matching repos have 0 downloads. Enable "Show 0-download repos" to inspect them.'
                          : 'No matching PEFT LoRA repositories found. Try enabling "Include derivatives".'}
                      </Typography>
                    )}

                    {visibleItems.map((item) => {
                      const hasMultiSub = item.subfolders?.length > 1;
                      const sub = hasMultiSub
                        ? item.id in selectedSubs && item.subfolders.includes(selectedSubs[item.id])
                          ? selectedSubs[item.id]
                          : (item.subfolder || item.subfolders[0] || '')
                        : (item.subfolder || '');
                      const key = `${item.id}|${sub}`;
                      const info = inspections[key];
                      const isBusy = Boolean(inspectBusy[key]);
                      const iErr = inspectErrs[key];
                      const localMatch = local?.items?.find((e) => sameRepo(e.repo, item.id) && (e.subfolder || '') === sub);
                      const isInstalled = hasMultiSub ? Boolean(localMatch) : (item.installed && (item.subfolder || '') === sub) || Boolean(localMatch);
                      const installedPath = localMatch?.path || item.local_path;
                      const showItemBase =
                        item.base_model &&
                        (!displayBase || item.base_model.trim().toLowerCase() !== displayBase.toLowerCase());

                      return (
                        <Box key={item.id} sx={[cardSurface('neutral'), { p: 1.5, borderRadius: '14px' }]}>
                          <Box sx={{ display: 'flex', alignItems: 'flex-start', gap: 1, flexWrap: 'wrap' }}>
                            <Box sx={{ flex: 1, minWidth: 200 }}>
                              <Link
                                href={`https://huggingface.co/${item.id}`}
                                target="_blank"
                                rel="noreferrer"
                                underline="hover"
                                sx={{ fontFamily: mono, fontSize: '0.85rem', fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 0.4, overflowWrap: 'anywhere' }}
                              >
                                {item.id}
                                <OpenInNewRounded sx={{ fontSize: 14, flexShrink: 0 }} />
                              </Link>
                              <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75, mt: 0.5, alignItems: 'center' }}>
                                <Typography variant="caption" color="text.secondary">
                                  {formatPlural(item.downloads, 'download', 'downloads')} · {formatPlural(item.likes, 'like', 'likes')}
                                </Typography>
                                {!hasMultiSub && sub && (
                                  <Chip
                                    size="small"
                                    variant="outlined"
                                    component="a"
                                    clickable
                                    href={`https://huggingface.co/${item.id}/tree/main/${sub}`}
                                    target="_blank"
                                    rel="noreferrer"
                                    label={`dir: ${sub}/`}
                                    sx={{ fontFamily: mono, fontSize: '0.7rem' }}
                                  />
                                )}
                                {item.source === 'derivative' && <Chip size="small" variant="outlined" label="derivative" />}
                                {item.gated && <Chip size="small" color="warning" variant="outlined" label="gated" />}
                                {isInstalled && <Chip size="small" color="success" variant="outlined" label="installed" />}
                              </Box>
                              {hasMultiSub && (
                                <Box sx={{ mt: 1 }}>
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
                                      minWidth: 180,
                                      maxWidth: '100%',
                                      '& .MuiOutlinedInput-root': { height: 32, fontSize: '0.75rem', fontFamily: mono },
                                      '& .MuiSelect-select': { py: 0.5 },
                                    }}
                                  >
                                    {item.subfolders.map((sf) => (
                                      <MenuItem key={sf || '__root__'} value={sf} sx={{ fontFamily: mono, fontSize: '0.78rem' }}>
                                        {sf ? `${sf}/` : 'root (/)'}
                                      </MenuItem>
                                    ))}
                                  </TextField>
                                </Box>
                              )}
                              {showItemBase && (
                                <Typography variant="caption" color="text.secondary" sx={{ fontFamily: mono, display: 'block', mt: 0.5, overflowWrap: 'anywhere' }}>
                                  base: {item.base_model}
                                </Typography>
                              )}
                            </Box>
                            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
                              <Button size="small" variant="outlined" loading={isBusy} onClick={() => inspectOne(item.id, sub)}>
                                Check config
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
                                  loading={dlBusy}
                                  disabled={dlBusy || downloading || (info && !info.compatible)}
                                  onClick={() => startDownload(item.id, '', sub)}
                                >
                                  Download
                                </Button>
                              )}
                            </Box>
                          </Box>
                          {iErr && (
                            <Typography variant="caption" color="error" sx={{ display: 'block', mt: 0.75 }}>
                              {iErr}
                            </Typography>
                          )}
                          {job?.state === 'failed' && job.error && sameRepo(job.repo, item.id) && (job.subfolder || '') === sub && (
                            <Typography variant="caption" color="error" sx={{ display: 'block', mt: 0.75 }}>
                              Download failed: {job.error}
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
                  onChange={(e) => {
                    directReqId.current += 1;
                    setDirectBusy(false);
                    setDirectRepo(e.target.value);
                    setDirectInfo(null);
                    setDirectErr('');
                  }}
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
                    loading={dlBusy}
                    disabled={!directRepo.trim() || dlBusy || downloading || (directInfo && !directInfo.compatible)}
                    onClick={() => startDownload(directRepo.trim(), directInfo?.revision || '', directInfo?.subfolder || '')}
                  >
                    Download
                  </Button>
                  {(() => {
                    const directLocalMatch = directInfo
                      ? local?.items?.find((e) => sameRepo(e.repo, directInfo.repo) && (e.subfolder || '') === (directInfo.subfolder || ''))
                      : null;
                    const directInstalled = Boolean(directInfo?.installed || directLocalMatch);
                    const directInstalledPath = directLocalMatch?.path || directInfo?.local_path;
                    return directInstalled && directInstalledPath ? (
                      <Button size="small" variant="tonal" onClick={() => pickPath(directInstalledPath)}>
                        Use installed
                      </Button>
                    ) : null;
                  })()}
                </Box>
                {directErr && <Typography variant="caption" color="error">{directErr}</Typography>}
                {job?.state === 'failed' && job.error && sameRepo(job.repo, directInfo?.repo || directRepo.trim()) && (job.subfolder || '') === (directInfo?.subfolder || '') && (
                  <Typography variant="caption" color="error">Download failed: {job.error}</Typography>
                )}
                <InspectDetails info={directInfo} />
              </Box>
            </Box>
          )}
        </Box>
      </DialogContent>

      <DialogActions
        sx={{
          px: { xs: 2, sm: 3 },
          py: 1.5,
          borderTop: 1,
          borderColor: 'divider',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 1,
        }}
      >
        <Box sx={{ flex: 1, minWidth: 0, display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
          {currentValue && currentValue !== 'off' && (
            <Button color="inherit" size="small" onClick={() => pickPath('off')}>
              Disable LoRA (off)
            </Button>
          )}
          <RateFooter rateLimit={displayRateLimit} searchRes={tab === 1 ? searchRes : null} />
        </Box>
        <Button onClick={onClose}>Close</Button>
      </DialogActions>
    </Dialog>
  );
}

import DownloadRounded from '@mui/icons-material/DownloadRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import LinearProgress from '@mui/material/LinearProgress';
import Link from '@mui/material/Link';
import MenuItem from '@mui/material/MenuItem';
import Tab from '@mui/material/Tab';
import Tabs from '@mui/material/Tabs';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import { useEffect, useRef, useState } from 'react';
import CollectionBrowser from './CollectionBrowser.jsx';
import { mono } from './theme.jsx';
import { api, gib, profileProblem, usePoll } from './util.js';

function size(bytes) {
  if (bytes >= 2 ** 30) return gib(bytes);
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(1)}\u00a0MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)}\u00a0KiB`;
  return `${bytes}\u00a0B`;
}

const shortOnSpace = (model) => model.available_bytes != null && model.remaining_bytes > model.available_bytes;

function diskSpace(bytes, round = Math.ceil) {
  if (bytes < 2 ** 30) return size(bytes);
  return `${(round(10 * bytes / 2 ** 30) / 10).toFixed(1)}\u00a0GiB`;
}

// Stay subscribed to an active transfer when the Models page unmounts.
export function useDownloads({ data, disabled, active, refresh, notify, onStarted }) {
  const [open, setOpen] = useState(false);
  const profiles = data?.profiles ?? [];
  const engine = data?.engine;
  const [catalog, setCatalog] = useState(null);
  const [selected, setSelected] = useState('');
  const [fromSetup, setFromSetup] = useState(false);
  const [collection, setCollection] = useState();
  const [directRepo, setDirectRepo] = useState('');
  const [openTab, setOpenTab] = useState('presets');
  const [updateMode, setUpdateMode] = useState(false);
  const [showSeq, setShowSeq] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [loadError, setLoadError] = useState('');
  const revision = useRef(0);
  const visible = useRef(false);

  const job = catalog?.job;
  const running = job?.state === 'downloading';
  const phase = job?.phase === 'checking' ? 'Checking' : job?.phase === 'resolving' ? 'Resolving HF' : 'Downloading';
  const percent = running && job.total ? Math.floor(100 * job.bytes / job.total) : 0;
  const id = running ? job.id : selected || job?.id;
  const models = catalog?.models ?? [];
  const root = catalog?.root?.replace(/\/$/, '');
  const weightsPath = (m) => {
    const weights = m.files.find((f) => f.name.endsWith('.faf') && f.name !== 'vision.faf');
    return weights ? `${root}/${m.dir}/${weights.name}` : '';
  };
  // The installer leaves files but no Web UI job. Offer to resume before verifying a complete bundle.
  const partials = models.filter((m) => !m.installed && m.remaining_bytes < m.size);
  const local = partials.length ? partials : models.filter((m) => m.installed);
  const current = profiles.find((p) => p.name === engine?.profile);
  const forCurrent = (m) => {
    const path = weightsPath(m);
    return Boolean(path) && path === current?.weights;
  };
  // An empty installation has a seeded profile, not a user choice. Start with the first bundle that fits.
  const fallback = fromSetup ? models.find((m) => !m.blocked && !shortOnSpace(m)) : models.find(forCurrent);
  const model = models.find((m) => m.id === id) ?? local.find(forCurrent) ?? local[0] ?? fallback ?? models[0];
  const modelWeights = model ? weightsPath(model) : '';
  const matches = modelWeights ? profiles.filter((p) => p.weights === modelWeights) : [];
  // Preview the one matching download while the last profile still lacks files. Only Start changes .active.
  const suggested = current?.missing?.length && matches.length === 1 && job?.id === model?.id &&
    (running || (job?.state === 'complete' && model?.verified && !profileProblem(matches[0], engine) && !matches[0].path_issues?.length))
    ? matches[0].name : undefined;

  useEffect(() => {
    if (!active) setOpen(false);
  }, [active]);
  useEffect(() => {
    visible.current = open && active;
  }, [open, active]);

  function select(id) {
    setSelected(id);
    setUpdateMode(false);
    setError('');
  }

  function show(id, setup = false, opts = {}) {
    setFromSetup(setup);
    if (!busy) {
      setUpdateMode(Boolean(opts.replace));
      if (opts.repo) {
        setDirectRepo(opts.repo);
        setOpenTab('direct');
      } else {
        setDirectRepo('');
        setOpenTab(opts.tab || 'presets');
      }
      if (id !== undefined) {
        setSelected(id || selected);
      }
      setError('');
      setShowSeq((n) => n + 1);
    }
    location.hash = 'models';
    setOpen(true);
  }

  function close() {
    setUpdateMode(false);
    setOpen(false);
  }

  function forProfile(profile) {
    if (!profile || disabled || loadError) return null;
    const m = models.find((m) => {
      const path = weightsPath(m);
      return Boolean(path) && path === profile.weights;
    });
    if (!m || (running && job.id !== m.id)) return null;
    // Custom tokenizer, LoRA or cache paths cannot be repaired by this bundle.
    const issues = profile.path_issues ?? [];
    if (issues.some((issue) => !['not_found', 'checksum_mismatch'].includes(issue.status) ||
      !m.files.some((file) => issue.path === `${root}/${m.dir}/${file.name}`))) return null;
    if (!issues.length && !profile.missing?.includes('weights')) return null;
    const label = running ? 'Progress' : shortOnSpace(m) ? 'Check space' : m.blocked || m.installed ? 'Review files'
      : m.remaining_bytes < m.size ? 'Resume' : 'Download';
    const hint = running ? `${phase} · ${percent}%` : !m.blocked && !m.installed
      ? (m.size > 0 ? `${diskSpace(m.remaining_bytes)} to download` : 'File sizes resolved on download') : '';
    const warning = !running && shortOnSpace(m) ? `Not enough disk space for ${diskSpace(m.remaining_bytes)}` : '';
    return { label, hint, warning, open: () => show(m.id) };
  }

  usePoll(async () => {
    const current = ++revision.current;
    try {
      const next = await api('/api/downloads');
      if (current !== revision.current) return;
      setCatalog(next);
      setLoadError('');
      if (running && next.job?.state !== 'downloading') {
        refresh();
        if (!visible.current) notify(next.job?.error || `${model?.name || job.id} ${job.verify_only ? 'verification' : 'download'} ${next.job?.state || 'stopped'}`);
      }
    } catch (e) {
      if (current === revision.current) setLoadError(e.message);
    }
  }, running ? 1000 : 5000, !disabled && !busy && (open || running || !catalog), open);

  async function submit({ replace = false } = {}) {
    if (busy || !model) return;
    // A poll started before this action must not undo its response.
    revision.current++;
    setBusy(true);
    setError('');
    setSelected(model.id);
    try {
      const body = { id: model.id };
      if (replace && !running) body.replace = true;
      else if (model.installed && !running) body.verify_only = true;
      const next = await api(running ? '/api/downloads/cancel' : '/api/downloads', { method: 'POST', body });
      setCatalog(next);
      if (replace) setUpdateMode(false);
      if (!running && next.job && (!model.installed || replace || (body.verify_only && next.job.state === 'complete'))) onStarted?.();
      if (next.job?.state === 'complete') refresh();
    } catch (e) {
      setError(e.message);
      if (!visible.current) notify(e.message);
    } finally {
      setBusy(false);
    }
  }

  const startCustom = async ({ repo, weights, revision: pinnedRevision, url }) => {
    if (busy) return false;
    revision.current++;
    setBusy(true);
    setError('');
    try {
      const next = await api('/api/downloads', { method: 'POST', body: { repo, weights, revision: pinnedRevision, url, ...(updateMode ? { replace: true } : {}) } });
      setCatalog(next);
      setUpdateMode(false);
      if (next.job) onStarted?.();
      if (next.job?.id) setSelected(next.job.id);
      return true;
    } catch (e) {
      setError(e.message);
      if (!visible.current) notify(e.message);
      return false;
    } finally {
      setBusy(false);
    }
  };

  const clearError = () => setError('');

  return {
    open, show, close, forProfile, select, submit, startCustom, clearError, collection, setCollection,
    directRepo, setDirectRepo, openTab, updateMode, setUpdateMode, showSeq,
    catalog, model, matches, suggested, job, running, phase, percent, error, loadError, busy,
  };
}

export default function Downloads({ downloads, scanDirs, engine, pending, disabled, onEdit, onCreate, onStart }) {
  const { open, show, close, select, submit, startCustom, clearError, catalog, model, matches, job, running, phase, percent, error, loadError, busy } = downloads;
  const contentRef = useRef(null);
  const [tab, setTab] = useState('presets');
  const models = catalog?.models ?? [];
  const root = catalog?.root?.replace(/\/$/, '');
  const hasNearNativeOption = models.some(
    (m) => m.files?.some((f) => f.name.includes('near_native')) || /near[-_ ]native/i.test(m.name || ''),
  );
  const target = model && `${root}/${model.dir}`;
  const profile = matches.length === 1 ? matches[0] : null;
  const startProblem = profileProblem(profile, engine);
  const last = job?.id === model?.id ? job : null;
  // An installer run can finish a failed transfer while this dialog is closed.
  const problem = error || model?.blocked || ((!model?.installed || last?.verify_only) && last?.error);
  const verified = model?.verified && !running && !problem && !loadError;
  const stopped = engine?.status === 'stopped' || (engine?.status === 'failed' && engine.exit_code != null);
  const canStart = verified && stopped && engine.checker_ok !== false && !pending && !busy && !disabled && matches.length === 1 &&
    !startProblem && !profile.path_issues?.length;
  const partial = model?.size > 0 && model?.remaining_bytes < model?.size;
  const guidance = matches.length > 1 ? 'Several profiles use these files. Choose one in Models.'
    : !profile ? 'Create a profile to use these files.'
    : startProblem || (profile.path_issues?.length ? 'Check file access in Settings.'
      : engine?.checker_ok === false ? 'The configuration checker is unavailable. Check the Web UI installation.'
      : ['missing', 'unavailable'].includes(engine?.status) ? 'Check the engine connection in Models before starting.'
      : !stopped ? 'Manage the running engine in Models.' : '');

  // Sync initial tab on open or explicit show() call; force presets while a job runs.
  useEffect(() => {
    if (running) {
      setTab('presets');
    } else if (open) {
      setTab(downloads.openTab || 'presets');
    } else {
      setTab('presets');
    }
    if (open) contentRef.current?.scrollTo(0, 0);
  }, [open, running, downloads.openTab, downloads.showSeq]);
  useEffect(() => {
    if (open && (problem || loadError) && tab !== 'direct') {
      setTab('presets');
      contentRef.current?.scrollTo(0, 0);
    }
  }, [open, tab, problem, loadError]);

  function closeCollection(id) {
    if (id) select(id);
    setTab('presets');
  }

  async function handleSelectCustom(req) {
    if (await startCustom(req)) setTab('presets');
  }

  const onPresets = tab === 'presets';

  return (
    <>
      <Button size="small" variant="tonal" startIcon={<DownloadRounded />} disabled={disabled} onClick={() => show()}>
        {running ? `${phase} ${percent}%` : 'Download weights'}
      </Button>
      <Dialog
        open={open}
        maxWidth="sm"
        fullWidth
        onClose={close}
        slotProps={{ paper: { sx: { m: { xs: 1.5, sm: 3 }, width: '100%' } } }}
      >
        <DialogTitle>Download weights</DialogTitle>
        <DialogContent ref={contentRef} sx={{ overflowWrap: 'anywhere' }}>
          {disabled && engine && <Alert severity="warning">Connection lost. Retrying…</Alert>}
          {!disabled && loadError && <Alert severity="error">{loadError} Retrying…</Alert>}
          {!catalog && !loadError && <LinearProgress aria-label="Loading models" />}
          {model && !running && (
            <Tabs
              value={tab}
              onChange={(_, next) => {
                clearError();
                if (next !== tab) downloads.setUpdateMode?.(false);
                setTab(next);
              }}
              variant="scrollable"
              scrollButtons="auto"
              aria-label="Download source"
              sx={{ mb: 1.5, borderBottom: '1px solid', borderColor: 'md.outlineVariant', minHeight: 40, '& .MuiTab-root': { minHeight: 40, py: 0.75, textTransform: 'none' } }}
            >
              <Tab value="presets" label="Presets" disabled={busy} />
              <Tab value="collections" label="HF Collections" disabled={busy} />
              <Tab value="direct" label="Direct repo" disabled={busy} />
            </Tabs>
          )}
          {!onPresets && !running ? (
            <>
              {error && <Alert severity="error" sx={{ mb: 1.5 }}>{error}</Alert>}
              <CollectionBrowser
                key={`${tab}:${downloads.showSeq}`}
                mode={tab}
                models={models}
                onClose={closeCollection}
                onSelectCustom={handleSelectCustom}
                initialURL={downloads.collection}
                initialDirect={downloads.directRepo}
                updateMode={Boolean(downloads.updateMode)}
                remember={downloads.setCollection}
              />
            </>
          ) : model && (
            <Box sx={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: 2, pt: 1 }}>
              <TextField
                select
                label="Model"
                value={model.id}
                slotProps={{ select: { renderValue: () => model.name } }}
                disabled={running || busy}
                onChange={(e) => select(e.target.value)}
                sx={{ '& .MuiSelect-select': { whiteSpace: 'normal', overflowWrap: 'anywhere' } }}
              >
                {models.map((m) => (
                  <MenuItem key={m.id} value={m.id} sx={{ whiteSpace: 'normal' }}>
                    {m.name} · {m.installed ? 'Installed' : m.size > 0 ? diskSpace(m.size) : 'live from HF'}
                    {shortOnSpace(m) && ' · Not enough disk space'}
                  </MenuItem>
                ))}
              </TextField>
              {(() => {
                const isNearNative = model.files?.some((f) => f.name.includes('near_native'));
                const isSpeedy = model.files?.some((f) => f.name.includes('speedy'));
                const packLine = isNearNative
                  ? 'Heavier pack: Speedy already has near-zero KLD vs baseline, so Near-Native brings little practical gain for the extra RAM and slower decode.'
                  : isSpeedy
                    ? hasNearNativeOption
                      ? 'Recommended fast pack: near-zero KLD vs unquantized baseline — Near-Native brings little practical quality gain for the extra RAM and slower decode.'
                      : 'Recommended fast pack: near-zero KLD vs unquantized baseline.'
                    : null;
                return (
                  <Box sx={{ mt: -1, px: 0.5, display: 'grid', gap: 0.75 }}>
                    {packLine && (
                      <Typography variant="caption" color="text.secondary">
                        {packLine}
                      </Typography>
                    )}
                    <Typography variant="caption" color="text.secondary">
                      Decode tok/s varies with MTP draft acceptance (code/math highest, prose/translation lower).
                    </Typography>
                  </Box>
                );
              })()}
              {running && (
                <Box>
                  <Typography variant="body2">{job.file ? `${phase} ${job.file}` : 'Preparing…'}</Typography>
                  <LinearProgress aria-label={phase} variant="determinate" value={percent} sx={{ my: 1 }} />
                  <Typography variant="body2" sx={{ fontVariantNumeric: 'tabular-nums', color: 'md.onSurface' }}>{size(job.bytes)} of {size(job.total)} · {percent}%</Typography>
                  <Typography variant="caption">
                    {job.verify_only ? 'Checking .faf compatibility and local files. No files will change.'
                      : 'You can close this window. Cancel keeps partial files for your next download.'}
                  </Typography>
                </Box>
              )}
              {problem && (!running || error) && <Alert severity="error">{problem}</Alert>}
              {!running && model.installed && !problem && (
                <Alert severity={verified ? 'success' : 'info'}>
                  {verified ? (model.format ? `Compatible (${model.format}).` : 'Verified locally.') : 'Files found. Verify .faf compatibility locally before starting here.'}
                  {verified && profile && ` Profile: ${profile.name}.`}
                </Alert>
              )}
              {verified && guidance && <Alert severity={startProblem || engine?.checker_ok === false ? 'warning' : 'info'}>{guidance}</Alert>}
              {!running && !model.installed && !model.blocked && (
                <Box>
                  <Typography variant="subtitle2" color="text.primary">
                    {model.size > 0 ? `${diskSpace(model.remaining_bytes)} of disk space needed` : 'File sizes resolved on download'}
                    {model.available_bytes != null && ` · ${diskSpace(model.available_bytes, Math.floor)} available`}
                  </Typography>
                  {partial && (
                    <Typography variant="body2">Resume checks existing files and continues interrupted downloads.</Typography>
                  )}
                </Box>
              )}
              <Box>
                <Typography variant="subtitle2" color="text.primary">Source on Hugging Face</Typography>
                <Link href={`https://huggingface.co/${model.repo}${model.revision ? `/tree/${model.revision}` : ''}`} target="_blank" rel="noreferrer">{model.repo}</Link>
              </Box>
              <Box>
                <Typography variant="subtitle2" color="text.primary">Folder in faf</Typography>
                <Typography variant="body2" sx={{ fontFamily: mono }}>{target}</Typography>
                {root === '/models' && (
                  <Typography variant="caption">On the host, look in the models folder you chose during installation.</Typography>
                )}
              </Box>
              <Box sx={{ bgcolor: 'md.surfaceContainerLowest', border: '1px solid', borderColor: 'md.outlineVariant', p: { xs: 1.25, sm: 1.5 }, borderRadius: '14px', display: 'grid', gap: 1 }}>
                {model.files.map((f) => (
                  <Box key={f.name} sx={{ display: 'flex', justifyContent: 'space-between', gap: 1 }}>
                    <Typography variant="caption" sx={{ fontFamily: mono, letterSpacing: 0, color: 'md.onSurface' }}>{f.name}</Typography>
                    <Typography variant="caption" sx={{ whiteSpace: 'nowrap', fontVariantNumeric: 'tabular-nums', color: 'md.onSurfaceVariant' }}>{f.size > 0 ? size(f.size) : 'HF live'}</Typography>
                  </Box>
                ))}
                {verified && (
                  <Button size="small" disabled={disabled || busy} onClick={submit}>Verify files again</Button>
                )}
              </Box>
              {scanDirs && !scanDirs.includes(catalog.root) && (
                <Alert severity="warning">Add {catalog.root} to Scan folders in Settings to see these files in the editor.</Alert>
              )}
            </Box>
          )}
        </DialogContent>
        <DialogActions sx={{ flexWrap: 'wrap', '& > button': { px: { xs: 1, sm: 2 } } }}>
          <Button onClick={close}>{running ? 'Hide' : 'Close'}</Button>
          {onPresets && model?.installed && !running && !problem && matches.length <= 1 && (
            <Button variant={verified && !canStart ? 'contained' : 'text'} disabled={disabled || busy} onClick={() => {
              close();
              if (profile) onEdit(profile.name);
              else onCreate(model.id);
            }}>
              {profile ? 'Open profile' : 'New profile'}
            </Button>
          )}
          {onPresets && canStart && (
            <Button variant="contained" onClick={() => {
              close();
              onStart(profile.name);
            }}>
              Start
            </Button>
          )}
          {onPresets && model && (!verified || downloads.updateMode) && (
            <Button
              variant="contained"
              color={running ? 'error' : downloads.updateMode && model.installed ? 'warning' : 'primary'}
              loading={busy}
              disabled={disabled || (!running && (Boolean(loadError) || (!model.installed && Boolean(model.blocked))))}
              onClick={() => submit({ replace: Boolean(downloads.updateMode && model.installed && !running) })}
            >
              {running ? (job.verify_only ? 'Cancel check' : 'Cancel download')
                : downloads.updateMode && model.installed ? 'Update files'
                : model.installed ? 'Verify files'
                : partial ? 'Resume'
                : last?.state === 'failed' ? 'Retry'
                : model.size > 0 ? `Download ${diskSpace(model.size)}` : 'Download latest'}
            </Button>
          )}
        </DialogActions>
      </Dialog>
    </>
  );
}

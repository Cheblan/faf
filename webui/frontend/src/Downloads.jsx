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
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import { useEffect, useRef, useState } from 'react';
import { mono } from './theme.jsx';
import { api, gib, profileProblem, usePoll } from './util.js';

function size(bytes) {
  if (bytes >= 2 ** 30) return gib(bytes);
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(1)}\u00a0MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)}\u00a0KiB`;
  return `${bytes}\u00a0B`;
}

export default function Downloads({ open, setOpen, profiles, scanDirs, engine, pending, disabled, refresh, notify, onEdit, onCreate, onStart }) {
  const [catalog, setCatalog] = useState(null);
  const [selected, setSelected] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [loadError, setLoadError] = useState('');
  const revision = useRef(0);
  const contentRef = useRef(null);

  const job = catalog?.job;
  const running = job?.state === 'downloading';
  const phase = job?.phase === 'checking' ? 'Checking' : 'Downloading';
  const percent = running ? Math.floor(100 * job.bytes / job.total) : 0;
  const id = running ? job.id : selected || job?.id;
  const models = catalog?.models ?? [];
  const root = catalog?.root.replace(/\/$/, '');
  const weightsPath = (m) => {
    const weights = m.files.find((f) => f.name.endsWith('.faf') && f.name !== 'vision.faf');
    return `${root}/${m.dir}/${weights?.name}`;
  };
  // The installer leaves files but no Web UI job. Offer to resume before verifying a complete bundle.
  const partials = models.filter((m) => !m.installed && m.remaining_bytes < m.size);
  const local = partials.length ? partials : models.filter((m) => m.installed);
  const activeWeights = profiles.find((p) => p.name === engine?.profile)?.weights;
  const model = models.find((m) => m.id === id) ?? local.find((m) => weightsPath(m) === activeWeights) ?? local[0] ?? models[0];
  const target = model && `${root}/${model.dir}`;
  const weights = model && weightsPath(model);
  const matches = profiles.filter((p) => p.weights === weights);
  const profile = matches.find((p) => p.name === model?.id) ?? matches[0];
  const startProblem = profileProblem(profile, engine);
  const last = job?.id === model?.id ? job : null;
  // An installer run can finish a failed transfer while this dialog is closed.
  const problem = error || model?.blocked || ((!model?.installed || last?.verify_only) && last?.error);
  const verified = model?.verified && !running && !problem && !loadError;
  const stopped = engine?.status === 'stopped' || (engine?.status === 'failed' && engine.exit_code != null);
  const canStart = verified && stopped && engine.checker_ok !== false && !pending && !busy && !disabled && matches.length === 1 &&
    !startProblem && !profile.path_issues?.length;
  const partial = model?.remaining_bytes < model?.size;

  // Reveal progress or errors after a user scrolls down to inspect the files.
  useEffect(() => {
    if (open) contentRef.current?.scrollTo(0, 0);
  }, [open, running, problem, loadError]);

  usePoll(async () => {
    const current = revision.current;
    try {
      const next = await api('/api/downloads');
      if (current !== revision.current) return;
      setCatalog(next);
      setLoadError('');
      if (running && next.job?.state !== 'downloading') {
        refresh();
        if (!open) notify(next.job?.error || `${model.name} ${job.verify_only ? 'verification' : 'download'} ${next.job?.state || 'stopped'}`);
      }
    } catch (e) {
      if (current === revision.current) setLoadError(e.message);
    }
  }, running ? 1000 : 5000, !disabled && !busy && (open || running || !catalog), open);

  async function submit() {
    // A poll started before this action must not undo its response.
    revision.current++;
    setBusy(true);
    setError('');
    setSelected(model.id);
    try {
      const body = { id: model.id };
      if (model.installed && !running) body.verify_only = true;
      const next = await api(running ? '/api/downloads/cancel' : '/api/downloads', { method: 'POST', body });
      setCatalog(next);
      if (next.job?.state === 'complete') refresh();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Button size="small" variant="tonal" startIcon={<DownloadRounded />} disabled={disabled} onClick={() => setOpen(true)}>
        {running ? `${phase} ${percent}%` : 'Download weights'}
      </Button>
      <Dialog
        open={open}
        maxWidth="sm"
        fullWidth
        onClose={() => setOpen(false)}
        slotProps={{ paper: { sx: { m: { xs: 1.5, sm: 3 }, width: '100%' } } }}
      >
        <DialogTitle>Download weights</DialogTitle>
        <DialogContent ref={contentRef} sx={{ overflowWrap: 'anywhere' }}>
          {loadError && <Alert severity="error">{loadError} Retrying…</Alert>}
          {!catalog && !loadError && <LinearProgress aria-label="Loading models" />}
          {model && (
            <Box sx={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: 2, pt: 1 }}>
              <TextField
                select
                label="Model"
                value={model.id}
                slotProps={{ select: { renderValue: () => model.name } }}
                disabled={running || busy}
                onChange={(e) => {
                  setSelected(e.target.value);
                  setError('');
                }}
              >
                {models.map((m) => (
                  <MenuItem key={m.id} value={m.id} sx={{ whiteSpace: 'normal' }}>
                    {m.name} · {m.installed ? 'Installed' : gib(m.size)}
                  </MenuItem>
                ))}
              </TextField>
              {running && (
                <Box>
                  <Typography variant="body2">{job.file ? `${phase} ${job.file}` : 'Preparing…'}</Typography>
                  <LinearProgress aria-label={phase} variant="determinate" value={percent} sx={{ my: 1 }} />
                  <Typography variant="body2">{size(job.bytes)} of {size(job.total)} · {percent}%</Typography>
                  <Typography variant="caption">
                    {job.verify_only ? 'Checking local files against SHA-256. No files will change.'
                      : 'You can close this window. Cancel keeps partial files for your next download.'}
                  </Typography>
                </Box>
              )}
              {problem && (!running || error) && <Alert severity="error">{problem}</Alert>}
              {!running && model.installed && !problem && (
                <Alert severity={verified ? 'success' : 'info'}>
                  {verified ? 'SHA-256 verified.' : 'Files found. Verify SHA-256 locally before starting here.'}
                  {verified && (profile ? ` Profile: ${profile.name}.` : ' Create a profile to use these files.')}
                </Alert>
              )}
              {verified && startProblem && <Alert severity="warning">{startProblem}</Alert>}
              {!running && !model.installed && !model.blocked && (
                <Box>
                  <Typography variant="subtitle2" color="text.primary">
                    {size(model.remaining_bytes)} needed
                    {model.available_bytes != null && ` · ${size(model.available_bytes)} available`}
                  </Typography>
                  {partial && (
                    <Typography variant="body2">Resume checks existing files and continues interrupted downloads.</Typography>
                  )}
                </Box>
              )}
              <Box>
                <Typography variant="subtitle2" color="text.primary">Source on Hugging Face</Typography>
                <Link href={`https://huggingface.co/${model.repo}/tree/${model.revision}`} target="_blank" rel="noreferrer">{model.repo}</Link>
              </Box>
              <Box>
                <Typography variant="subtitle2" color="text.primary">Destination on server</Typography>
                <Typography variant="body2" sx={{ fontFamily: mono }}>{target}</Typography>
              </Box>
              <Box sx={{ bgcolor: 'md.surfaceContainer', p: { xs: 1, sm: 1.5 }, borderRadius: '12px', display: 'grid', gap: 1 }}>
                {model.files.map((f) => (
                  <Box key={f.name} sx={{ display: 'flex', justifyContent: 'space-between', gap: 1 }}>
                    <Typography variant="caption" sx={{ fontFamily: mono, letterSpacing: 0 }}>{f.name}</Typography>
                    <Typography variant="caption" sx={{ whiteSpace: 'nowrap' }}>{size(f.size)}</Typography>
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
          <Button onClick={() => setOpen(false)}>{running ? 'Hide' : 'Close'}</Button>
          {model?.installed && !running && !problem && (
            <Button variant={verified && !canStart ? 'contained' : 'text'} disabled={disabled || busy} onClick={() => {
              setOpen(false);
              if (profile) onEdit(profile.name);
              else onCreate(model.id);
            }}>
              {profile ? 'Open profile' : 'New profile'}
            </Button>
          )}
          {canStart && (
            <Button variant="contained" onClick={() => {
              setOpen(false);
              onStart(profile.name);
            }}>
              Start
            </Button>
          )}
          {model && !verified && (
            <Button
              variant="contained"
              color={running ? 'error' : 'primary'}
              loading={busy}
              disabled={disabled || (!running && (Boolean(loadError) || (!model.installed && Boolean(model.blocked))))}
              onClick={submit}
            >
              {running ? (job.verify_only ? 'Cancel check' : 'Cancel download')
                : model.installed ? 'Verify files'
                : partial ? 'Resume'
                : last?.state === 'failed' ? 'Retry'
                : `Download ${gib(model.size)}`}
            </Button>
          )}
        </DialogActions>
      </Dialog>
    </>
  );
}

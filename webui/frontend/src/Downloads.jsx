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
import { useRef, useState } from 'react';
import { mono } from './theme.jsx';
import { api, gib, usePoll } from './util.js';

const size = (bytes) => bytes >= 2 ** 30 ? gib(bytes) : `${(bytes / 2 ** 20).toFixed(1)}\u00a0MiB`;

export default function Downloads({ profiles, scanDirs, disabled, refresh, notify, onEdit, onCreate }) {
  const [open, setOpen] = useState(false);
  const [catalog, setCatalog] = useState(null);
  const [selected, setSelected] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [loadError, setLoadError] = useState('');
  const revision = useRef(0);

  const job = catalog?.job;
  const running = job?.state === 'downloading';
  const percent = running ? Math.floor(100 * job.bytes / job.total) : 0;
  const id = running ? job.id : selected || job?.id;
  const models = catalog?.models ?? [];
  const model = models.find((m) => m.id === id) ?? models[0];
  const target = model && `${catalog.root.replace(/\/$/, '')}/${model.dir}`;
  const weights = model?.files.find((f) => f.name.endsWith('.faf') && f.name !== 'vision.faf');
  const profile = model?.installed && profiles.find((p) => p.weights === `${target}/${weights?.name}`);
  const last = job?.id === model?.id ? job : null;

  usePoll(async () => {
    const current = revision.current;
    try {
      const next = await api('/api/downloads');
      if (current !== revision.current) return;
      setCatalog(next);
      setLoadError('');
      if (running && next.job?.state !== 'downloading') {
        refresh();
        if (!open) notify(next.job?.error || `${model.name} download ${next.job?.state || 'stopped'}`);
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
      setCatalog(await api(running ? '/api/downloads/cancel' : '/api/downloads', {
        method: 'POST', body: { id: model.id },
      }));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Button size="small" variant="tonal" startIcon={<DownloadRounded />} disabled={disabled} onClick={() => setOpen(true)}>
        {running ? `Downloading ${percent}%` : 'Download weights'}
      </Button>
      <Dialog
        open={open}
        maxWidth="sm"
        fullWidth
        onClose={() => setOpen(false)}
        slotProps={{ paper: { sx: { m: { xs: 1.5, sm: 3 }, width: '100%' } } }}
      >
        <DialogTitle>Download weights</DialogTitle>
        <DialogContent sx={{ overflowWrap: 'anywhere' }}>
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
                  <Typography variant="body2">{job.file || 'Preparing'} · {gib(job.bytes)} of {gib(job.total)} ({percent}%)</Typography>
                  <LinearProgress aria-label="Download progress" variant="determinate" value={percent} sx={{ my: 1 }} />
                  <Typography variant="body2">Hide to download in the background. Cancel to pause and resume later.</Typography>
                </Box>
              )}
              {error || last?.error ? (
                <Alert severity="error">{error || last.error}</Alert>
              ) : model.installed ? (
                <Alert severity="success">{profile ? `Installed for ${profile.name}.` : 'Installed. Create a profile to use these files.'}</Alert>
              ) : last?.state === 'cancelled' && (
                <Alert severity="info">Download cancelled. You can resume it later.</Alert>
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
              </Box>
              {scanDirs && !scanDirs.includes(catalog.root) && (
                <Alert severity="warning">Add {catalog.root} to Scan folders in Settings to see these files in the editor.</Alert>
              )}
            </Box>
          )}
        </DialogContent>
        <DialogActions sx={{ flexWrap: 'wrap' }}>
          <Button onClick={() => setOpen(false)}>{running ? 'Hide' : 'Close'}</Button>
          {model && (model.installed && !running ? (
            <Button variant="contained" disabled={disabled} onClick={() => {
              setOpen(false);
              if (profile) onEdit(profile.name);
              else onCreate(model.id);
            }}>
              {profile ? 'Open profile' : 'New profile'}
            </Button>
          ) : (
            <Button variant="contained" color={running ? 'error' : 'primary'} loading={busy} disabled={disabled} onClick={submit}>
              {running ? 'Cancel download' : last?.state === 'cancelled' ? 'Resume' : last?.state === 'failed' ? 'Retry' : `Download ${gib(model.size)}`}
            </Button>
          ))}
        </DialogActions>
      </Dialog>
    </>
  );
}

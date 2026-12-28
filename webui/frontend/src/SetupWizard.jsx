import AddRounded from '@mui/icons-material/AddRounded';
import CheckCircleOutlineRounded from '@mui/icons-material/CheckCircleOutlineRounded';
import CloseRounded from '@mui/icons-material/CloseRounded';
import DeleteOutlineRounded from '@mui/icons-material/DeleteOutlineRounded';
import DownloadRounded from '@mui/icons-material/DownloadRounded';
import FolderOutlined from '@mui/icons-material/FolderOutlined';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Chip from '@mui/material/Chip';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import IconButton from '@mui/material/IconButton';
import Step from '@mui/material/Step';
import StepLabel from '@mui/material/StepLabel';
import Stepper from '@mui/material/Stepper';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import { useEffect, useState } from 'react';
import { mono } from './theme.jsx';
import { api } from './util.js';

const STEPS = ['Start', 'Model folders', 'Summary'];

function statusChip(entry) {
  if (!entry.exists) return { label: 'Not found', color: 'error' };
  if (!entry.readable) return { label: 'Not readable', color: 'warning' };
  if (entry.models > 0) return { label: `${entry.models} ${entry.models === 1 ? 'model' : 'models'}`, color: 'success' };
  return { label: 'Empty', color: 'default' };
}

export default function SetupWizard({ open, initialStep = 0, config, paths, profiles = [], engine, onClose, onSaved, onChooseModel, notify }) {
  const [step, setStep] = useState(initialStep);
  const [newDir, setNewDir] = useState('');
  const [listenHost, setListenHost] = useState('');
  const [listenPort, setListenPort] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (open) {
      setStep(initialStep);
    }
  }, [open, initialStep]);

  useEffect(() => {
    if (open) {
      setError(null);
      setNewDir('');
      setListenHost(config?.listen_host || config?.active_listen_host || '');
      setListenPort(String(config?.listen_port || config?.active_listen_port || 5380));
    }
  }, [open, initialStep, config]);

  const scanDirs = config?.scan_dirs ?? [];
  const statuses = config?.scan_dir_status ?? scanDirs.map((path) => ({ path, exists: false, readable: false, models: 0 }));
  const firstRun = config ? !config.setup_done : false;

  async function saveConfig(body, closeAfter = false) {
    setBusy(true);
    setError(null);
    let ok = false;
    try {
      const updated = await api('/api/webui/config', { method: 'PUT', body });
      onSaved?.(updated);
      ok = true;
      if (closeAfter) {
        notify?.('Setup saved');
        onClose?.();
      }
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
    return ok;
  }

  function addDir() {
    const trimmed = newDir.trim();
    if (!trimmed) return;
    if (!trimmed.startsWith('/')) {
      setError('Enter an absolute path starting with /');
      return;
    }
    if (scanDirs.includes(trimmed)) {
      setNewDir('');
      return;
    }
    setNewDir('');
    saveConfig({ scan_dirs: [...scanDirs, trimmed] });
  }

  async function saveListen() {
    const trimmedPort = listenPort.trim();
    const parsedPort = trimmedPort === '' ? 0 : Number(trimmedPort);
    if (!Number.isInteger(parsedPort) || parsedPort < 0 || parsedPort > 65535) {
      setError('Port must be an integer between 1 and 65535 (or empty for startup default).');
      return;
    }
    const ok = await saveConfig({ listen_host: listenHost.trim(), listen_port: parsedPort });
    if (ok) notify?.('Listen settings saved (restart faf-webui to apply)');
  }

  function removeDir(target) {
    if (scanDirs.length <= 1) return;
    saveConfig({ scan_dirs: scanDirs.filter((d) => d !== target) });
  }

  async function chooseModel() {
    if (await saveConfig({ setup_done: true })) {
      onClose();
      onChooseModel();
    }
  }

  const readyProfiles = profiles.filter((p) => p.weights_ok && !p.missing?.length && !p.path_issues?.length);
  const weightsCount = paths?.weights?.length ?? 0;
  const incomplete = profiles.some((p) =>
    p.weights_ok && (p.missing?.length || p.path_issues?.some((issue) => issue.status === 'checksum_mismatch')),
  );
  const missingFiles = !readyProfiles.length && (!weightsCount || incomplete);
  const needsModel = step === 2 && missingFiles;
  const needsProfile = step === 2 && !readyProfiles.length && !missingFiles;
  const shortcut = firstRun && missingFiles;
  const ngramCount = paths?.ngram?.length ?? 0;
  const tokenizerCount = paths?.tokenizer?.length ?? 0;
  const loraCount = Math.max(0, (paths?.['lm-head-lora']?.length ?? 1) - 1);

  return (
    <Dialog
      open={open}
      onClose={busy ? undefined : onClose}
      fullWidth
      maxWidth="sm"
      slotProps={{ paper: { sx: { borderRadius: '16px', bgcolor: 'md.surfaceContainerHigh' } } }}
    >
      <DialogTitle sx={{ display: 'flex', alignItems: 'center', gap: 1, pb: 1 }}>
        <Typography variant="h6" component="span" sx={{ mr: 'auto' }}>
          {firstRun ? 'Welcome to faf' : 'Web UI Setup'}
        </Typography>
        <IconButton size="small" aria-label="Close setup" disabled={busy} onClick={onClose}>
          <CloseRounded fontSize="small" />
        </IconButton>
      </DialogTitle>

      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 2.5, pt: 1 }}>
        <Stepper activeStep={step} alternativeLabel>
          {STEPS.map((label) => (
            <Step key={label}>
              <StepLabel>{label}</StepLabel>
            </Step>
          ))}
        </Stepper>

        {error && <Alert severity="error">{error}</Alert>}

        {step === 0 && (
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
            {shortcut && (
              <>
                <Typography variant="body2">
                  Choose a model to see the download size and where the files will go. Nothing downloads until you confirm.
                </Typography>
                <Button variant="contained" startIcon={<DownloadRounded />} loading={busy} onClick={chooseModel}>
                  Choose a model
                </Button>
              </>
            )}
            <Typography variant="body2" color="md.onSurfaceVariant">
              {shortcut ? 'Already have model files? Use Next to add their folders.'
                : 'Add folders to find models on this server. You can change the search folders later in Settings.'}
            </Typography>
            <Box sx={{ display: 'grid', gridTemplateColumns: '120px 1fr', gap: 1, p: 2, borderRadius: '12px', bgcolor: 'md.surfaceContainer' }}>
              <Typography variant="body2" color="md.onSurfaceVariant">Runtime</Typography>
              <Typography variant="body2" sx={{ fontFamily: mono }}>{config?.runtime || 'auto'}</Typography>
              <Typography variant="body2" color="md.onSurfaceVariant">Target</Typography>
              <Typography variant="body2" sx={{ fontFamily: mono, wordBreak: 'break-all' }}>{config?.target || '—'}</Typography>
              <Typography variant="body2" color="md.onSurfaceVariant">Engine</Typography>
              <Typography variant="body2" sx={{ fontFamily: mono }}>{engine?.status || 'unknown'}</Typography>
              <Typography variant="body2" color="md.onSurfaceVariant">Profiles dir</Typography>
              <Typography variant="body2" sx={{ fontFamily: mono, wordBreak: 'break-all' }}>{config?.profiles_dir || '—'}</Typography>
            </Box>
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1, pt: 0.5 }}>
              <Typography variant="subtitle2">Web UI listen address</Typography>
              <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
                <TextField
                  size="small"
                  label="Listen address"
                  placeholder="0.0.0.0"
                  value={listenHost}
                  onChange={(e) => setListenHost(e.target.value)}
                  disabled={busy}
                  sx={{ flex: '1 1 180px', '& .MuiOutlinedInput-root': { borderRadius: '10px', fontFamily: mono } }}
                />
                <TextField
                  size="small"
                  label="Port"
                  placeholder="5380"
                  value={listenPort}
                  onChange={(e) => setListenPort(e.target.value)}
                  disabled={busy}
                  sx={{ width: 110, '& .MuiOutlinedInput-root': { borderRadius: '10px', fontFamily: mono } }}
                />
                <Button variant="tonal" disabled={busy} onClick={saveListen}>
                  Save
                </Button>
              </Box>
              <Typography variant="caption" color="md.onSurfaceVariant">
                Currently listening on <Box component="span" sx={{ fontFamily: mono }}>{config?.active_listen_host || '—'}:{config?.active_listen_port || '—'}</Box>. Changes apply after restarting <Box component="span" sx={{ fontFamily: mono }}>faf-webui</Box>.
              </Typography>
              {config?.restart_required && (
                <Alert severity="info">
                  Saved listen address differs from the running process. Restart faf-webui to apply.
                </Alert>
              )}
            </Box>
          </Box>
        )}

        {step === 1 && (
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
            <Typography variant="body2" color="md.onSurfaceVariant">
              Add absolute paths to find existing model files. Downloads always use the server's model directory.
            </Typography>

            <Box sx={{ display: 'flex', gap: 1 }}>
              <TextField
                size="small"
                fullWidth
                label="Add folder path"
                placeholder="/mnt/models"
                value={newDir}
                onChange={(e) => setNewDir(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    addDir();
                  }
                }}
                disabled={busy}
                sx={{ '& .MuiOutlinedInput-root': { borderRadius: '10px', fontFamily: mono } }}
              />
              <Button variant="contained" startIcon={<AddRounded />} disabled={busy || !newDir.trim()} onClick={addDir} sx={{ flexShrink: 0 }}>
                Add
              </Button>
            </Box>

            <Box sx={{ display: 'flex', flexDirection: 'column', gap: 0.75 }}>
              {statuses.map((entry) => {
                const chip = statusChip(entry);
                return (
                  <Box
                    key={entry.path}
                    sx={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 1,
                      px: 1.5,
                      py: 1,
                      borderRadius: '10px',
                      bgcolor: 'md.surfaceContainer',
                    }}
                  >
                    <FolderOutlined fontSize="small" sx={{ color: 'md.onSurfaceVariant', flexShrink: 0 }} />
                    <Typography variant="body2" sx={{ fontFamily: mono, flex: 1, minWidth: 0, wordBreak: 'break-all' }}>
                      {entry.path}
                    </Typography>
                    <Chip size="small" label={chip.label} color={chip.color} variant="outlined" />
                    <IconButton
                      size="small"
                      aria-label={`Remove ${entry.path}`}
                      disabled={busy || scanDirs.length <= 1}
                      onClick={() => removeDir(entry.path)}
                    >
                      <DeleteOutlineRounded fontSize="small" />
                    </IconButton>
                  </Box>
                );
              })}
            </Box>

            <Typography variant="caption" color="md.onSurfaceVariant">
              Discovered: {weightsCount} weights, {ngramCount} n-gram tables, {tokenizerCount} tokenizers, {loraCount} LoRA adapters.
            </Typography>
          </Box>
        )}

        {step === 2 && (
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
              {needsModel ? <DownloadRounded color="primary" /> : needsProfile ? <FolderOutlined color="primary" /> : <CheckCircleOutlineRounded color="success" />}
              <Typography variant="subtitle1">
                {needsModel ? (incomplete ? 'Check model files' : 'Get your first model') : needsProfile ? 'Set up a profile' : 'Setup summary'}
              </Typography>
            </Box>
            <Box sx={{ p: 2, borderRadius: '12px', bgcolor: 'md.surfaceContainer', display: 'flex', flexDirection: 'column', gap: 0.75 }}>
              <Typography variant="body2">
                Scan folders: <strong>{scanDirs.length}</strong> · Weight files: <strong>{weightsCount}</strong>
              </Typography>
              <Typography variant="body2">
                Profiles: <strong>{readyProfiles.length}</strong> ready out of <strong>{profiles.length}</strong>
              </Typography>
            </Box>
            <Typography variant="body2" color="md.onSurfaceVariant">
              {needsModel
                ? 'Choose a model to check local files and see how much you need to download. You can also do this later in Models.'
                : needsProfile
                ? 'Found local weights. In Models, edit a profile or choose New profile. Select your weights and tokenizer in Settings.'
                : 'You can reopen this setup anytime using the Repeat setup button in the sidebar or in Settings.'}
            </Typography>
          </Box>
        )}
      </DialogContent>

      <DialogActions sx={{ px: { xs: 2, sm: 3 }, pb: 2.5, flexWrap: 'wrap', '& > button': { px: { xs: 1, sm: 2 } } }}>
        {needsModel || firstRun ? (
          <Button disabled={busy} onClick={() => saveConfig({ setup_done: true }, true)} sx={{ mr: 'auto' }}>
            {needsModel ? 'Finish' : 'Skip'}
          </Button>
        ) : (
          <Button disabled={busy} onClick={onClose} sx={{ mr: 'auto' }}>
            Close
          </Button>
        )}
        {step > 0 && (
          <Button disabled={busy} onClick={() => setStep((s) => s - 1)}>
            Back
          </Button>
        )}
        {step < STEPS.length - 1 ? (
          <Button variant="contained" disabled={busy} onClick={() => setStep((s) => s + 1)}>
            Next
          </Button>
        ) : needsModel ? (
          <Button variant="contained" loading={busy} onClick={chooseModel}>
            Choose a model
          </Button>
        ) : needsProfile ? (
          <Button variant="contained" loading={busy} onClick={async () => {
            if (await saveConfig({ setup_done: true }, true)) location.hash = 'models';
          }}>
            Open Models
          </Button>
        ) : (
          <Button variant="contained" loading={busy} onClick={() => saveConfig({ setup_done: true, scan_dirs: scanDirs }, true)}>
            Finish setup
          </Button>
        )}
      </DialogActions>
    </Dialog>
  );
}

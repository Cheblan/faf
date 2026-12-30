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
import { useEffect, useRef, useState } from 'react';
import LafMark from './LafMark.jsx';
import { cardSurface, mono } from './theme.jsx';
import { api } from './util.js';

const STEPS = ['Start', 'Model folders', 'Summary'];

function statusChip(entry) {
  if (!entry.exists) return { label: 'Not found', color: 'error' };
  if (!entry.readable) return { label: 'Not readable', color: 'warning' };
  if (entry.models > 0) return { label: `${entry.models} ${entry.models === 1 ? 'model' : 'models'}`, color: 'success' };
  return { label: 'Empty', color: 'default' };
}

export default function SetupWizard({ open, initialStep = 0, config, configError, onRetryConfig, downloadRoot, paths, profiles = [], engine, onClose, onSaved, onChooseModel, notify }) {
  const [step, setStep] = useState(initialStep);
  const [newDir, setNewDir] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [advanced, setAdvanced] = useState(null);
  const errorRef = useRef(null);

  useEffect(() => {
    if (!open) setAdvanced(null);
    else if (error) errorRef.current?.scrollIntoView({ block: 'start' });
  }, [error, open]);

  useEffect(() => {
    if (open) {
      setStep(initialStep);
    }
  }, [open, initialStep]);

  useEffect(() => {
    if (open) {
      setError(null);
      setNewDir('');
    }
  }, [open, initialStep]);

  const configReady = Boolean(config);
  const scanDirs = config?.scan_dirs ?? [];
  const statuses = config?.scan_dir_status ?? scanDirs.map((path) => ({ path, exists: false, readable: false, models: 0 }));
  const firstRun = config ? !config.setup_done : false;
  const modelsRoot = downloadRoot || config?.default_scan_dirs?.[0];

  function changeStep(next) {
    setError(null);
    setStep(next);
  }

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

  async function addDir() {
    const trimmed = newDir.trim();
    if (busy || !trimmed) return;
    if (!trimmed.startsWith('/')) {
      setError('Enter an absolute path starting with /');
      return;
    }
    if (scanDirs.includes(trimmed)) {
      setError('This folder is already in the list.');
      return;
    }
    if (await saveConfig({ scan_dirs: [...scanDirs, trimmed] })) setNewDir('');
  }

  function removeDir(target) {
    if (scanDirs.length <= 1) return;
    saveConfig({ scan_dirs: scanDirs.filter((d) => d !== target) });
  }

  function chooseModel() {
    onClose();
    onChooseModel();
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
  const loraCount = Math.max(0, (paths?.lora?.length ?? 1) - 1);

  return (
    <Dialog
      open={open}
      onClose={busy ? undefined : onClose}
      fullWidth
      maxWidth="sm"
      slotProps={{ paper: { sx: { m: { xs: 1.5, sm: 3 }, width: '100%', borderRadius: '24px', bgcolor: 'md.surfaceContainerHigh' } } }}
    >
      <DialogTitle sx={{ display: 'flex', alignItems: 'center', gap: 1.5, pb: 1, px: { xs: 2, sm: 3 } }}>
        <LafMark size={40} variant="dark" spin={false} />
        <Typography variant="h6" component="span" sx={{ mr: 'auto' }}>
          {firstRun ? 'Welcome to faf' : 'Web UI Setup'}
        </Typography>
        <IconButton size="small" aria-label="Close setup" disabled={busy} onClick={onClose}>
          <CloseRounded fontSize="small" />
        </IconButton>
      </DialogTitle>

      {/* Each step opens at the top, even after scrolling a long folder list. */}
      <DialogContent key={step} sx={{ display: 'flex', flexDirection: 'column', gap: 2.5, pt: 1, px: { xs: 2, sm: 3 } }}>
        <Stepper activeStep={step} alternativeLabel>
          {STEPS.map((label) => (
            <Step key={label}>
              <StepLabel>{label}</StepLabel>
            </Step>
          ))}
        </Stepper>

        {configError && (
          <Alert
            severity="error"
            action={onRetryConfig ? <Button color="inherit" size="small" onClick={onRetryConfig}>Retry</Button> : undefined}
            sx={{ flexShrink: 0 }}
          >
            {configError}
          </Alert>
        )}
        {error && <Alert ref={errorRef} severity="error" sx={{ flexShrink: 0 }}>{error}</Alert>}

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
            <Box
              component="details"
              sx={{ '& .MuiTextField-root': { minWidth: 0 }, overflowWrap: 'anywhere' }}
              open={advanced ?? (!firstRun || Boolean(config?.restart_required))}
              onToggle={(e) => setAdvanced(e.currentTarget.open)}
            >
              <Typography component="summary" variant="subtitle2" sx={{ display: 'list-item', cursor: 'pointer', py: 1.5 }}>
                System and network settings
              </Typography>
              <Box sx={{ display: 'grid', gridTemplateColumns: 'auto minmax(0, 1fr)', gap: 1, p: 2, borderRadius: '14px', bgcolor: 'md.surfaceContainerLowest', border: '1px solid', borderColor: 'md.outlineVariant' }}>
                <Typography variant="body2" color="md.onSurfaceVariant">Runtime</Typography>
                <Typography variant="body2" sx={{ fontFamily: mono }}>{config?.runtime || 'auto'}</Typography>
                <Typography variant="body2" color="md.onSurfaceVariant">Target</Typography>
                <Typography variant="body2" sx={{ fontFamily: mono, wordBreak: 'break-all' }}>{config?.target || '—'}</Typography>
                <Typography variant="body2" color="md.onSurfaceVariant">Engine</Typography>
                <Typography variant="body2" sx={{ fontFamily: mono }}>{engine?.status || 'unknown'}</Typography>
                <Typography variant="body2" color="md.onSurfaceVariant">Profiles dir</Typography>
                <Typography variant="body2" sx={{ fontFamily: mono, wordBreak: 'break-all' }}>{config?.profiles_dir || '—'}</Typography>
                {modelsRoot && (
                  <>
                    <Typography variant="body2" color="md.onSurfaceVariant">Downloads dir</Typography>
                    <Typography variant="body2" sx={{ fontFamily: mono, wordBreak: 'break-all' }}>{modelsRoot}</Typography>
                  </>
                )}
              </Box>
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1, pt: 0.5 }}>
              <Typography variant="body2" color="md.onSurfaceVariant">
                To change where this panel listens, open <strong>Settings → Web UI network</strong>. You can test a new address before saving it.
              </Typography>
            </Box>
            </Box>
          </Box>
        )}

        {step === 1 && (
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
            <Typography variant="body2" color="md.onSurfaceVariant">
              Add absolute paths to find existing model files. Downloads are saved to{' '}
              {modelsRoot ? (
                <Box component="code" sx={{ fontFamily: mono, color: 'md.onSurface', overflowWrap: 'anywhere' }}>
                  {modelsRoot}
                </Box>
              ) : (
                "the server's model directory"
              )}.
            </Typography>

            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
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
                disabled={busy || !configReady}
                sx={{ '& .MuiOutlinedInput-root': { borderRadius: '10px', fontFamily: mono } }}
              />
              <Button variant="contained" startIcon={<AddRounded />} disabled={busy || !configReady || !newDir.trim()} onClick={addDir} sx={{ flexShrink: 0, px: { xs: 1, sm: 2 } }}>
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
                      display: 'grid',
                      gridTemplateColumns: { xs: 'auto minmax(0, 1fr) auto', sm: 'auto minmax(0, 1fr) auto auto' },
                      alignItems: 'center',
                      columnGap: 1,
                      rowGap: 0.5,
                      px: 1.5,
                      py: 1,
                      borderRadius: '12px',
                      bgcolor: 'md.surfaceContainerLowest',
                      border: '1px solid',
                      borderColor: 'md.outlineVariant',
                    }}
                  >
                    <FolderOutlined fontSize="small" sx={{ color: 'md.onSurfaceVariant' }} />
                    <Typography variant="body2" sx={{ fontFamily: mono }}>
                      {entry.path}
                    </Typography>
                    <Chip size="small" label={chip.label} color={chip.color} variant="outlined" sx={{ gridColumn: { xs: 2, sm: 'auto' }, justifySelf: 'start' }} />
                    <IconButton
                      size="small"
                      sx={{ gridColumn: -2, gridRow: 1 }}
                      aria-label={`Remove ${entry.path}`}
                      disabled={busy || !configReady || scanDirs.length <= 1}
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
            <Box sx={[cardSurface('neutral'), { p: 2, borderRadius: '16px', display: 'flex', flexDirection: 'column', gap: 0.75, fontVariantNumeric: 'tabular-nums' }]}>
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
          <Button disabled={busy || !configReady} onClick={() => saveConfig({ setup_done: true }, true)} sx={{ mr: 'auto' }}>
            {needsModel ? 'Finish' : 'Skip'}
          </Button>
        ) : (
          <Button disabled={busy} onClick={onClose} sx={{ mr: 'auto' }}>
            Close
          </Button>
        )}
        {step > 0 && (
          <Button disabled={busy} onClick={() => changeStep(step - 1)}>
            Back
          </Button>
        )}
        {step < STEPS.length - 1 ? (
          <Button variant={step === 0 && firstRun ? 'tonal' : 'contained'} disabled={busy} onClick={() => changeStep(step + 1)}>
            Next
          </Button>
        ) : needsModel ? (
          <Button variant="contained" loading={busy} onClick={chooseModel}>
            Choose a model
          </Button>
        ) : needsProfile ? (
          <Button variant="contained" loading={busy} disabled={!configReady} onClick={async () => {
            if (await saveConfig({ setup_done: true }, true)) location.hash = 'models';
          }}>
            Open Models
          </Button>
        ) : (
          <Button variant="contained" loading={busy} disabled={!configReady} onClick={() => saveConfig({ setup_done: true, scan_dirs: scanDirs }, true)}>
            Finish setup
          </Button>
        )}
      </DialogActions>
    </Dialog>
  );
}

import AddRounded from '@mui/icons-material/AddRounded';
import CheckRounded from '@mui/icons-material/CheckRounded';
import TokenRounded from '@mui/icons-material/TokenRounded';
import ContentCopyRounded from '@mui/icons-material/ContentCopyRounded';
import DeleteOutlineRounded from '@mui/icons-material/DeleteOutlineRounded';
import DownloadRounded from '@mui/icons-material/DownloadRounded';
import PlayArrowRounded from '@mui/icons-material/PlayArrowRounded';
import RefreshRounded from '@mui/icons-material/RefreshRounded';
import SwapHorizRounded from '@mui/icons-material/SwapHorizRounded';
import TuneRounded from '@mui/icons-material/TuneRounded';
import ViewInArOutlined from '@mui/icons-material/ViewInArOutlined';
import WarningRounded from '@mui/icons-material/WarningRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import IconButton from '@mui/material/IconButton';
import ListSubheader from '@mui/material/ListSubheader';
import MenuItem from '@mui/material/MenuItem';
import Skeleton from '@mui/material/Skeleton';
import TextField from '@mui/material/TextField';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useEffect, useState } from 'react';
import Downloads from './Downloads.jsx';
import { cardSurface, mono } from './theme.jsx';
import { CopyBlock, Empty } from './ui.jsx';
import { api, count, gib, profileBytes, profileProblem, profileUrl } from './util.js';

const NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

function humanTokens(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return String(n);
  if (v >= 1_048_576 && v % 1_048_576 === 0) return `${v / 1_048_576}M`;
  if (v >= 1_000_000) return `${+(v / 1_048_576).toFixed(1)}M`;
  if (v >= 1024 && v % 1024 === 0) return `${v / 1024}K`;
  if (v >= 1000) return `${+(v / 1024).toFixed(1)}K`;
  return count(v);
}

function copyName(source, profiles) {
  const taken = new Set(profiles.map((p) => p.name));
  for (let n = 1; ; n++) {
    const suffix = n === 1 ? '-copy' : `-copy-${n}`;
    const candidate = source.slice(0, 64 - suffix.length) + suffix;
    if (!taken.has(candidate)) return candidate;
  }
}

function DuplicateDialog({ source, profiles, onClose, onDone }) {
  const [name, setName] = useState(() => copyName(source, profiles));
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const taken = profiles.some((p) => p.name === name);
  const problem = taken
    ? 'A profile with this name already exists.'
    : !NAME.test(name) && 'Letters, digits, . _ - (max 64), starting with a letter or digit.';

  async function submit(event) {
    event.preventDefault();
    if (busy || problem) return;
    setBusy(true);
    try {
      await api('/api/profiles', { method: 'POST', body: { name, from: source } });
      await onDone(name);
      onClose();
    } catch (e) {
      setError(e.message);
      setBusy(false);
    }
  }

  return (
    <Dialog open onClose={busy ? undefined : onClose} maxWidth="xs" fullWidth slotProps={{ paper: { component: 'form', onSubmit: submit } }}>
      <DialogTitle>Duplicate {source}</DialogTitle>
      <DialogContent>
        <TextField
          autoFocus
          fullWidth
          label="New profile name"
          value={name}
          onChange={(e) => {
            setName(e.target.value);
            setError(null);
          }}
          error={Boolean(problem || error)}
          helperText={error || problem || undefined}
          sx={{ mt: 1 }}
        />
      </DialogContent>
      <DialogActions>
        <Button variant="text" disabled={busy} onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" variant="contained" loading={busy} disabled={Boolean(problem)}>
          Duplicate
        </Button>
      </DialogActions>
    </Dialog>
  );
}

function IconAction({ label, icon: Icon, disabled, onClick }) {
  return (
    <Tooltip title={label}>
      <span>
        <IconButton aria-label={label} disabled={disabled} onClick={onClick}>
          <Icon fontSize="small" />
        </IconButton>
      </span>
    </Tooltip>
  );
}

function ProfileRow({ profile, engine, offline, pending, download, onOpenDownloads, onAction, onActivate, onEdit, onDuplicate, onDelete }) {
  const active = engine.profile === profile.name;
  const up = ['running', 'starting', 'stopping'].includes(engine.status) || (engine.status === 'failed' && engine.exit_code == null);
  const serving = active && up;
  const problem = profileProblem(profile, engine);
  const broken = Boolean(problem);
  const blocked = offline || Boolean(pending) || ['stopping', 'missing', 'unavailable'].includes(engine.status);
  const hint = broken && !serving && download?.hint;
  const Lead = hint ? DownloadRounded : broken ? WarningRounded : serving ? TokenRounded : ViewInArOutlined;
  const title = profile.model_id || profile.name;
  const totalBytes = profileBytes(profile);
  const sizeLabel = gib(totalBytes);
  const sizeTitle =
    profile.ngram_in_ram && profile.ngram_bytes != null && profile.weights_bytes != null
      ? `Weights ${gib(profile.weights_bytes)} + n-gram ${gib(profile.ngram_bytes)} (in RAM)`
      : undefined;
  const state = serving
    ? ({ running: engine.stale ? 'Restart to apply' : 'Running', starting: 'Starting', stopping: 'Stopping' }[engine.status] ?? 'Failed')
    : null;

  const hasTotalCap = Number(profile.total_capacity) > 0;
  const slotLabel = profile.slots
    ? `${profile.slots} concurrent ${Number(profile.slots) === 1 ? 'chat' : 'chats'}${
        profile.capacity ? ` · ${humanTokens(profile.capacity)} context each` : ''
      }${hasTotalCap ? ` (${humanTokens(profile.total_capacity)} shared pool)` : ''}`
    : hasTotalCap
      ? `${humanTokens(profile.total_capacity)} shared pool`
      : null;

  const facts = [
    profile.name !== title && profile.name,
    slotLabel,
    `port ${profile.port}`,
  ].filter(Boolean);

  const missingWeights = Boolean(profile.missing?.includes('weights'));
  const hasChecksumMismatch = Boolean(profile.path_issues?.some((i) => i.status === 'checksum_mismatch'));
  const hasFixableFiles = Boolean(profile.missing?.length || profile.path_issues?.length);
  const canFixAccess = engine?.runtime === 'supervisor' && !['unavailable', 'missing'].includes(engine.status);
  const hasAccessIssue = canFixAccess && Boolean(
    profile.path_issues?.some((i) => i.status === 'permission_denied' || i.status === 'protect_home'),
  );
  const downloadLabel = download
    ? download.label === 'Download'
      ? 'Download files'
      : download.label === 'Review files'
        ? (hasChecksumMismatch ? 'Repair files' : 'Fix missing files')
        : download.label
    : null;
  const fixLabel = hasAccessIssue
    ? 'Fix file access'
    : hasChecksumMismatch
      ? 'Fix checksum mismatch'
      : 'Fix missing files';

  return (
    <Box
      component="li"
      aria-current={active ? 'true' : undefined}
      sx={[
        cardSurface(active ? 'hero' : 'neutral'),
        {
          borderRadius: '20px',
          position: 'relative',
          overflow: 'hidden',
          ...(active && {
            '&::before': {
              content: '""',
              position: 'absolute',
              left: 0,
              top: 14,
              bottom: 14,
              width: 3,
              borderRadius: '0 3px 3px 0',
              bgcolor: 'md.primary',
            },
          }),
        },
      ]}
    >
      <Box
        sx={{
          display: 'grid',
          gridTemplateColumns: { xs: 'auto minmax(0, 1fr)', md: '48px minmax(0, 1fr) 84px auto' },
          columnGap: { xs: 1.5, sm: 1.5 },
          rowGap: 1,
          alignItems: 'center',
          px: 2.25,
          py: 1.75,
        }}
      >
        <Box
          sx={{
            alignSelf: { xs: 'start', md: 'center' },
            width: { xs: 42, sm: 48 },
            height: { xs: 42, sm: 48 },
            display: 'grid',
            placeItems: 'center',
            borderRadius: '14px',
            bgcolor: hint ? 'md.infoContainer' : broken ? 'md.errorContainer' : serving ? 'md.monolithHero' : 'md.surfaceContainerHigh',
            color: hint ? 'md.onInfoContainer' : broken ? 'md.onErrorContainer' : serving ? 'md.monolithHeroInk' : 'md.onSurfaceVariant',
            border: serving || broken || hint ? 'none' : '1px solid',
            borderColor: 'md.outlineVariant',
          }}
        >
          <Lead />
        </Box>

        <Box sx={{ minWidth: 0 }}>
          <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', columnGap: 1, rowGap: 0.5 }}>
            <Typography variant="h6" component="h3" sx={{ overflowWrap: 'anywhere', color: 'md.onSurface' }}>
              {title}
            </Typography>
            {/* Running, Starting and Stopping already say it. */}
            {active && (!state || state === 'Failed') && (
              <Box
                component="span"
                sx={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 0.5,
                  px: 1,
                  py: 0.125,
                  borderRadius: '8px',
                  bgcolor: 'md.primaryContainer',
                  color: 'md.onPrimaryContainer',
                  typography: 'caption',
                  fontWeight: 600,
                }}
              >
                <CheckRounded sx={{ fontSize: 14 }} />
                Active ({offline
                  ? 'offline'
                  : engine.status === 'failed'
                    ? 'failed'
                    : engine.status === 'missing'
                      ? 'service missing'
                      : engine.status === 'unavailable'
                        ? 'unavailable'
                        : 'stopped'})
              </Box>
            )}
          </Box>
          <Typography variant="body2" sx={{ color: 'md.onSurfaceVariant', overflowWrap: 'anywhere', fontVariantNumeric: 'tabular-nums' }}>
            {facts.join(' · ')}
            {totalBytes != null && (
              <Box component="span" sx={{ display: { md: 'none' }, color: 'md.onSurface', fontWeight: 500 }}>
                {' '}
                · {sizeLabel}
              </Box>
            )}
          </Typography>
          <Typography
            noWrap
            variant="caption"
            component="p"
            title={profile.weights}
            sx={{ fontFamily: mono, color: 'md.onSurfaceVariant', opacity: 0.85, direction: 'rtl', textAlign: 'left', mt: 0.25 }}
          >
            <bdi>{profile.weights || 'default weights path'}</bdi>
          </Typography>
          {broken && (
            <Typography variant="caption" sx={{ display: 'block', color: hint ? 'md.info' : 'md.error', fontWeight: 600, mt: 0.5, overflowWrap: 'anywhere' }}>
              {hint || download?.warning || problem}
            </Typography>
          )}
        </Box>

        <Typography
          variant="subtitle1"
          title={sizeTitle}
          aria-label={sizeTitle || `Weights size: ${sizeLabel ?? 'unknown'}`}
          sx={{ display: { xs: 'none', md: 'block' }, textAlign: 'right', whiteSpace: 'nowrap', color: 'md.onSurface', fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}
        >
          {sizeLabel ?? '—'}
        </Typography>

        <Box sx={{ gridColumn: { xs: '1 / -1', md: 'auto' }, display: 'flex', flexWrap: { xs: 'wrap', md: 'nowrap' }, alignItems: 'center', justifyContent: 'flex-end', gap: 1.5 }}>
          <Box sx={{ display: { xs: !up && !active && !broken ? 'flex' : 'none', md: 'flex' }, width: { md: 88 }, justifyContent: 'center', flexShrink: 0 }}>
            {!up && !active && !broken && (
              <Button
                variant="text"
                size="small"
                disabled={blocked}
                onClick={() => onActivate(profile.name)}
                sx={{ px: 1.25, whiteSpace: 'nowrap', color: 'md.onSurfaceVariant' }}
              >
                Set active
              </Button>
            )}
          </Box>
          <Box sx={{ mr: { xs: 'auto', md: 0 }, flexShrink: 0 }}>
            {state ? (
              <Box
                component="span"
                sx={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  height: 32,
                  minWidth: 94,
                  px: 1.75,
                  borderRadius: '10px',
                  typography: 'button',
                  fontWeight: 600,
                  whiteSpace: 'nowrap',
                  bgcolor: engine.stale ? 'md.warningContainer' : 'md.primaryContainer',
                  color: engine.stale ? 'md.onWarningContainer' : 'md.onPrimaryContainer',
                  border: '1px solid',
                  borderColor: engine.stale ? 'transparent' : 'color-mix(in srgb, var(--mui-palette-md-primary) 28%, transparent)',
                }}
              >
                {state}
              </Box>
            ) : broken && download ? (
              <Button
                variant="contained"
                size="small"
                startIcon={<DownloadRounded />}
                onClick={download.open}
                aria-label={`${downloadLabel} for ${profile.name}`}
                sx={{ minWidth: 94 }}
              >
                {downloadLabel}
              </Button>
            ) : broken && hasFixableFiles ? (
              <Button
                variant="contained"
                size="small"
                startIcon={<TuneRounded />}
                disabled={offline}
                onClick={() => onEdit(profile.name)}
                aria-label={`${fixLabel} for ${profile.name}`}
                sx={{ minWidth: 94 }}
              >
                {fixLabel}
              </Button>
            ) : (
              <Button
                variant={active ? 'contained' : 'tonal'}
                size="small"
                startIcon={up ? <SwapHorizRounded /> : <PlayArrowRounded />}
                disabled={blocked || broken}
                onClick={() => onAction('start', profile.name)}
                sx={{ minWidth: 94 }}
              >
                {up ? 'Switch' : 'Start'}
              </Button>
            )}
          </Box>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.25, flexShrink: 0 }}>
            <IconAction label={`Edit ${profile.name} settings`} icon={TuneRounded} onClick={() => onEdit(profile.name)} />
            <IconAction label={`Duplicate ${profile.name}`} icon={ContentCopyRounded} disabled={offline} onClick={() => onDuplicate(profile.name)} />
            <IconAction
              label={serving ? 'Stop the engine to delete its profile' : `Delete ${profile.name}`}
              icon={DeleteOutlineRounded}
              disabled={offline || serving}
              onClick={() => onDelete(profile)}
            />
          </Box>
        </Box>
      </Box>
    </Box>
  );
}

function NewProfileDialog({ profiles, template, onClose, onDone }) {
  const [name, setName] = useState(() => profiles.some((p) => p.name === template) ? copyName(template, profiles) : template);
  const [source, setSource] = useState('blank');
  const [loaded, setTemplates] = useState(null);
  const templates = loaded ?? [];
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let alive = true;
    api('/api/templates')
      .then((list) => {
        if (!alive) return;
        setTemplates(list ?? []);
        if (template && list?.includes(template)) setSource(`template:${template}`);
      })
      .catch(() => { if (alive) setTemplates([]); });
    return () => {
      alive = false;
    };
  }, [template]);

  const taken = profiles.some((p) => p.name === name);
  const loadingTemplate = Boolean(template && !loaded);
  const problem = !name
    ? 'Enter a profile name.'
    : taken
      ? 'A profile with this name already exists.'
      : !NAME.test(name) && 'Letters, digits, . _ - (max 64), starting with a letter or digit.';

  async function submit(event) {
    event.preventDefault();
    if (busy || problem || loadingTemplate) return;
    setBusy(true);
    try {
      let body = { name, blank: true };
      if (source.startsWith('template:')) body = { name, template: source.slice('template:'.length) };
      else if (source.startsWith('profile:')) body = { name, from: source.slice('profile:'.length) };
      await api('/api/profiles', { method: 'POST', body });
      await onDone(name);
      onClose();
    } catch (e) {
      setError(e.message);
      setBusy(false);
    }
  }

  return (
    <Dialog open onClose={busy ? undefined : onClose} maxWidth="xs" fullWidth slotProps={{ paper: { component: 'form', onSubmit: submit } }}>
      <DialogTitle>New profile</DialogTitle>
      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
        <TextField
          autoFocus
          fullWidth
          label="Profile name"
          placeholder="my-model"
          value={name}
          onChange={(e) => {
            setName(e.target.value);
            setError(null);
          }}
          error={Boolean((name && problem) || error)}
          helperText={error || (name && problem) || undefined}
          sx={{ mt: 1 }}
        />
        <TextField
          select
          fullWidth
          sx={{ '& .MuiSelect-select': { whiteSpace: 'normal' } }}
          label="Start from"
          disabled={loadingTemplate}
          helperText={template && loaded && !templates.includes(template) ? 'Template unavailable. Select the downloaded files in Settings.' : undefined}
          value={source}
          onChange={(e) => setSource(e.target.value)}
        >
          <MenuItem value="blank">Blank profile</MenuItem>
          {templates.length > 0 && <ListSubheader aria-hidden>Default templates</ListSubheader>}
          {templates.map((t) => (
            <MenuItem key={`template:${t}`} value={`template:${t}`}>
              Default: {t}
            </MenuItem>
          ))}
          {profiles.length > 0 && <ListSubheader aria-hidden>Existing profiles</ListSubheader>}
          {profiles.map((p) => (
            <MenuItem key={`profile:${p.name}`} value={`profile:${p.name}`}>
              Copy of {p.name}
            </MenuItem>
          ))}
        </TextField>
      </DialogContent>
      <DialogActions>
        <Button variant="text" disabled={busy} onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" variant="contained" loading={busy || loadingTemplate} disabled={Boolean(problem)}>
          Create
        </Button>
      </DialogActions>
    </Dialog>
  );
}

function modelDirOf(weights) {
  if (!weights) return '';
  const i = weights.lastIndexOf('/');
  return i > 0 ? weights.slice(0, i) : '';
}

function DeleteProfileDialog({ profile, profiles, onClose, onDone }) {
  const dir = modelDirOf(profile.weights);
  const canDeleteWeights = Boolean(dir && profile.weights_ok);
  const [target, setTarget] = useState('profile');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const sharedWith = dir
    ? profiles.filter((p) => p.name !== profile.name && modelDirOf(p.weights) === dir).map((p) => p.name)
    : [];

  const options = [
    {
      id: 'profile',
      title: 'Profile only',
      desc: `Removes ${profile.name}.conf. Model files stay.`,
      disabled: false,
    },
    {
      id: 'weights',
      title: 'Weights only',
      desc: dir
        ? `Deletes ${dir}${profile.weights_bytes ? ` (${gib(profile.weights_bytes)})` : ''}. Keeps ${profile.name}.conf.`
        : 'No model weights path configured.',
      disabled: !canDeleteWeights,
    },
    {
      id: 'both',
      title: 'Profile + weights',
      desc: dir
        ? `Deletes both ${profile.name}.conf and ${dir}${profile.weights_bytes ? ` (${gib(profile.weights_bytes)})` : ''}.`
        : 'No model weights path configured.',
      disabled: !canDeleteWeights,
    },
  ];

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const qs = target === 'profile' ? '' : `?target=${encodeURIComponent(target)}`;
      await api(profileUrl(profile.name) + qs, { method: 'DELETE' });
      const msg =
        target === 'weights'
          ? `Deleted weights for ${profile.name}`
          : target === 'both'
            ? `Deleted ${profile.name} and weights`
            : `Deleted ${profile.name}`;
      onDone(msg);
      onClose();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open onClose={busy ? undefined : onClose} maxWidth="xs" fullWidth>
      <DialogTitle>Delete {profile.name}?</DialogTitle>
      <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
        {options.map((opt) => {
          const selected = target === opt.id;
          return (
            <Box
              key={opt.id}
              component="button"
              type="button"
              disabled={opt.disabled || busy}
              onClick={() => setTarget(opt.id)}
              sx={{
                textAlign: 'left',
                width: '100%',
                p: 1.5,
                borderRadius: 2,
                cursor: opt.disabled ? 'not-allowed' : 'pointer',
                opacity: opt.disabled ? 0.45 : 1,
                backgroundColor: selected ? 'rgba(238, 119, 152, 0.14)' : 'rgba(255, 255, 255, 0.03)',
                border: '1px solid',
                borderColor: selected ? 'rgba(238, 119, 152, 0.55)' : 'rgba(255, 255, 255, 0.10)',
                color: 'inherit',
                font: 'inherit',
              }}
            >
              <Typography variant="body2" sx={{ fontWeight: 600 }}>
                {opt.title}
              </Typography>
              <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block', mt: 0.25, wordBreak: 'break-all' }}>
                {opt.desc}
              </Typography>
            </Box>
          );
        })}
        {target !== 'profile' && sharedWith.length > 0 && (
          <Alert severity="warning" sx={{ mt: 0.5 }}>
            Also used by: {sharedWith.join(', ')}.
          </Alert>
        )}
        {error && (
          <Alert severity="error" sx={{ mt: 0.5 }}>
            {error}
          </Alert>
        )}
      </DialogContent>
      <DialogActions sx={{ px: 3, pb: 2.5 }}>
        <Button onClick={onClose} disabled={busy}>
          Cancel
        </Button>
        <Button variant="contained" color="primary" onClick={submit} disabled={busy}>
          {target === 'weights' ? 'Delete weights' : target === 'both' ? 'Delete both' : 'Delete'}
        </Button>
      </DialogActions>
    </Dialog>
  );
}

export default function Models({ data, scanDirs, offline, pending, ask, notify, refresh, onAction, onEdit, onProfileCreated, downloads }) {
  const [source, setSource] = useState(null);
  const [creating, setCreating] = useState(null);
  const [deleting, setDeleting] = useState(null);
  const [diskModels, setDiskModels] = useState([]);
  const [diskError, setDiskError] = useState('');
  const [updBusy, setUpdBusy] = useState(false);
  const [updModels, setUpdModels] = useState(null);
  const [updErr, setUpdErr] = useState('');

  const [notice, setNotice] = useState('');

  const checkModelUpdates = async () => {
    if (updBusy) return;
    setUpdBusy(true);
    setUpdErr('');
    try {
      const res = await api('/api/models/check-updates', { method: 'POST', body: {} });
      setUpdModels(res.models || []);
    } catch (e) {
      setUpdErr(e.message || 'Could not check model updates.');
    } finally {
      setUpdBusy(false);
    }
  };

  const loadDisk = async () => {
    try {
      const res = await api('/api/models/disk');
      setDiskModels(Array.isArray(res?.models) ? res.models : []);
      setDiskError('');
    } catch (e) {
      setDiskError(e.message || 'Could not load disk model folders.');
    }
  };

  useEffect(() => {
    if (!offline) loadDisk();
  }, [offline, data?.profiles?.length, downloads?.job?.state]);

  const extraDisk = diskModels.filter((m) => m.has_partial || !m.profiles || m.profiles.length === 0);

  const removeDiskFolder = (m) =>
    ask({
      title: `Delete ${m.dir}?`,
      body: `Deletes ${m.path}${m.size_bytes ? ` (${gib(m.size_bytes)})` : ''}, including any partial downloads.`,
      confirm: 'Delete files',
      danger: true,
      onConfirm: async () => {
        try {
          await api(`/api/models/disk/${encodeURIComponent(m.dir)}`, { method: 'DELETE' });
          setNotice(`Deleted ${m.dir}`);
        } catch (e) {
          notify(e.message);
        }
        await refresh();
        loadDisk();
      },
    });

  return (
    <section aria-labelledby="profiles-heading">
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1, mb: 1, px: 0.5, '& > button': { px: { xs: 1, sm: 1.75 } } }}>
        <Typography id="profiles-heading" variant="h6" component="h2" sx={{ mr: 'auto', flexBasis: { xs: '100%', sm: 'auto' } }}>
          Profiles
        </Typography>
        <Downloads
          downloads={downloads}
          engine={data?.engine}
          pending={pending}
          onStart={(name) => onAction('start', name)}
          profiles={data?.profiles ?? []}
          scanDirs={scanDirs}
          disabled={offline || !data}
          onEdit={onEdit}
          onCreate={setCreating}
        />
        <Button
          size="small"
          variant="outlined"
          startIcon={<RefreshRounded />}
          disabled={offline || !data || updBusy}
          onClick={checkModelUpdates}
        >
          {updBusy ? 'Checking…' : 'Check updates'}
        </Button>
        <Button
          size="small"
          variant="tonal"
          startIcon={<AddRounded />}
          disabled={offline || !data}
          onClick={() => setCreating('')}
        >
          New profile
        </Button>
      </Box>

      {updErr && (
        <Alert severity="error" onClose={() => setUpdErr('')} sx={{ mb: 1, overflowWrap: 'anywhere' }}>
          {updErr}
        </Alert>
      )}
      {updModels && (() => {
        const avail = updModels.filter((m) => m.update_available);
        const failed = updModels.filter((m) => m.error);
        const unverified = updModels.filter((m) => m.unverified && !m.update_available && !m.error);
        if (!avail.length && !failed.length && !unverified.length) {
          return (
            <Alert severity="success" onClose={() => setUpdModels(null)} sx={{ mb: 1 }}>
              {updModels.length ? `All ${updModels.length} tracked model pack${updModels.length === 1 ? ' is' : 's are'} up to date.` : 'No HF-tracked model packs found locally.'}
            </Alert>
          );
        }
        return (
          <Alert severity={avail.length ? 'warning' : failed.length ? 'error' : 'info'} onClose={() => setUpdModels(null)} sx={{ mb: 1.5 }}>
            <Box sx={{ display: 'grid', gap: 0.75 }}>
              {avail.map((m) => (
                <Box key={m.local_dir || m.dir} sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
                  <Typography variant="body2" sx={{ fontWeight: 600 }}>
                    {m.name}
                  </Typography>
                  <Typography variant="caption" sx={{ fontFamily: mono }}>
                    {m.changed_files?.length ? `changed: ${m.changed_files.join(', ')}` : 'new revision available'}
                  </Typography>
                  {(m.id || m.repo) && (
                    <Button
                      size="small"
                      variant="contained"
                      color="warning"
                      onClick={() => {
                        if (m.id) {
                          downloads.show?.(m.id, false, { replace: true });
                        } else {
                          const target = m.track_ref && m.track_ref !== 'main'
                            ? `https://huggingface.co/${m.repo}/tree/${m.track_ref}`
                            : m.repo;
                          downloads.show?.('', false, { repo: target, replace: true });
                        }
                      }}
                    >
                      Review update
                    </Button>
                  )}
                </Box>
              ))}
              {unverified.map((m) => (
                <Box key={m.local_dir || m.dir} sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap' }}>
                  <Typography variant="body2" sx={{ fontWeight: 600 }}>
                    {m.name}
                  </Typography>
                  <Typography variant="caption" color="text.secondary">
                    {m.note || 'No local manifest; file sizes match only.'}
                  </Typography>
                </Box>
              ))}
              {failed.map((m) => (
                <Typography key={m.local_dir || m.dir} variant="caption" color="error">
                  {m.name}: {m.error}
                </Typography>
              ))}
            </Box>
          </Alert>
        );
      })()}
      {notice && (
        <Alert role="status" severity="success" onClose={() => setNotice('')} sx={{ mb: 1, overflowWrap: 'anywhere' }}>
          {notice}
        </Alert>
      )}
      {data && ['missing', 'unavailable'].includes(data.engine?.status) && !offline && (() => {
        const engine = data.engine;
        const isContainer = engine.runtime === 'podman' || engine.runtime === 'docker';
        const guidance = engine.guidance || (engine.runtime === 'podman'
          ? (engine.status === 'unavailable'
            ? 'systemctl --user enable --now podman.socket && webui/up.sh'
            : 'webui/up.sh')
          : '');
        const isCommand = /^(?:sudo|systemctl|docker|podman|webui\/|\/|\.\.?\/)/i.test(guidance.trim());
        return (
          <Alert severity="warning" sx={{ mb: 1.5, '& .MuiAlert-message': { width: '100%' } }}>
            <Typography variant="subtitle2" sx={{ mb: 0.25 }}>
              {engine.status === 'missing' && !isContainer
                ? "Background engine service isn't installed or running yet"
                : engine.status === 'missing'
                  ? "Background engine container isn't installed or running yet"
                  : "Background engine service isn't reachable yet"}
            </Typography>
            {isCommand ? (
              <>
                <Typography variant="body2" sx={{ mb: 0.5 }}>
                  {/\bstatus\b/i.test(guidance)
                    ? 'Run this command on the host to check the engine service:'
                    : 'Run this command on the host to start or enable the engine service:'}
                </Typography>
                <CopyBlock label={/\bstatus\b/i.test(guidance) ? 'Check engine service' : 'Start engine service'} code={guidance} />
              </>
            ) : guidance ? (
              <Typography variant="body2">{guidance}</Typography>
            ) : null}
          </Alert>
        );
      })()}
      {diskError && !offline && (
        <Alert
          severity="warning"
          action={<Button color="inherit" size="small" onClick={loadDisk}>Retry</Button>}
          sx={{ mb: 1, overflowWrap: 'anywhere' }}
        >
          {diskError}
        </Alert>
      )}
      {!data && <Skeleton variant="rounded" height={220} />}

      {data && !data.profiles.length && (
        <Empty icon={ViewInArOutlined} mascot title="No profiles">
          <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 1.5 }}>
            <Typography variant="body2" color="text.secondary">
              Create a profile or add a .conf file to the profiles folder.
            </Typography>
            <Button variant="contained" startIcon={<AddRounded />} disabled={offline} onClick={() => setCreating('')}>
              New profile
            </Button>
          </Box>
        </Empty>
      )}

      {data && data.profiles.length > 0 && (
        <Box component="ul" sx={{ listStyle: 'none', p: 0, m: 0, display: 'flex', flexDirection: 'column', gap: 1.25 }}>
          {data.profiles.map((profile) => (
            <ProfileRow
              key={profile.name}
              profile={profile}
              download={downloads.forProfile(profile)}
              onOpenDownloads={() => downloads.show?.()}
              engine={data.engine}
              offline={offline}
              pending={pending}
              onAction={onAction}
              onActivate={async (name) => {
                try {
                  await api(`/api/profiles/${encodeURIComponent(name)}/activate`, { method: 'POST', body: {} });
                  notify(`Active profile set to ${name}`);
                  refresh();
                } catch (e) {
                  notify(e.message);
                }
              }}
              onEdit={onEdit}
              onDuplicate={setSource}
              onDelete={setDeleting}
            />
          ))}
        </Box>
      )}

      {creating !== null && (
        <NewProfileDialog
          template={creating}
          profiles={data?.profiles ?? []}
          onClose={() => setCreating(null)}
          onDone={async (name) => {
            onProfileCreated?.();
            await refresh();
            onEdit(name);
          }}
        />
      )}

      {source && (
        <DuplicateDialog
          source={source}
          profiles={data.profiles}
          onClose={() => setSource(null)}
          onDone={async (name) => {
            await refresh();
            setNotice(`Created ${name}`);
          }}
        />
      )}

      {deleting && (
        <DeleteProfileDialog
          profile={deleting}
          profiles={data?.profiles ?? []}
          onClose={() => setDeleting(null)}
          onDone={async (msg) => {
            setNotice(msg);
            await refresh();
            loadDisk();
          }}
        />
      )}

      {extraDisk.length > 0 && (
        <Box sx={{ mt: 3 }}>
          <Typography variant="subtitle2" sx={{ color: 'text.secondary', mb: 1, fontWeight: 600 }}>
            Unlinked &amp; partial model folders
          </Typography>
          <Box component="ul" sx={{ listStyle: 'none', p: 0, m: 0, display: 'flex', flexDirection: 'column', gap: 1 }}>
            {extraDisk.map((m) => {
              const status = m.has_partial && !m.default_weights ? 'Partial download' : m.has_partial ? `${m.default_weights} + partial` : m.default_weights;
              return (
                <Box
                  component="li"
                  key={m.dir}
                  sx={[
                    cardSurface('neutral'),
                    {
                      px: 2,
                      py: 1.25,
                      display: 'flex',
                      alignItems: 'center',
                      gap: 2,
                    },
                  ]}
                >
                  <Box sx={{ flex: 1, minWidth: 0 }}>
                    <Typography variant="body2" sx={{ fontWeight: 600, wordBreak: 'break-all' }}>
                      {m.dir}
                    </Typography>
                    <Typography variant="caption" sx={{ color: 'text.secondary', fontFamily: mono, display: 'block', wordBreak: 'break-all' }}>
                      {status} · {m.path}
                    </Typography>
                  </Box>
                  <Typography variant="body2" sx={{ fontFamily: mono, color: 'text.secondary', whiteSpace: 'nowrap' }}>
                    {gib(m.size_bytes)}
                  </Typography>
                  <IconAction
                    label={`Delete ${m.dir}`}
                    icon={DeleteOutlineRounded}
                    disabled={offline}
                    onClick={() => removeDiskFolder(m)}
                  />
                </Box>
              );
            })}
          </Box>
        </Box>
      )}
    </section>
  );
}

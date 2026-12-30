import CheckCircleOutlineRounded from '@mui/icons-material/CheckCircleOutlineRounded';
import OpenInNewRounded from '@mui/icons-material/OpenInNewRounded';
import SystemUpdateAltRounded from '@mui/icons-material/SystemUpdateAltRounded';
import WarningAmberRounded from '@mui/icons-material/WarningAmberRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Chip from '@mui/material/Chip';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import FormControlLabel from '@mui/material/FormControlLabel';
import Link from '@mui/material/Link';
import Switch from '@mui/material/Switch';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useEffect, useState } from 'react';
import { mix, mono } from './theme.jsx';
import { CopyBlock } from './ui.jsx';
import { api } from './util.js';

const POLL_MS = 15 * 60 * 1000;

function updateCommandDisplay(version) {
  return `(set -o pipefail &&\n  curl -fsSL https://raw.githubusercontent.com/Cheblan/faf/${version}/install.sh \\\n  | bash -s -- --webui --version ${version})`;
}

// Quiet opt-in toggle shown only inside Settings (off by default, zero outbound requests until enabled).
export function UpdateSetting() {
  const [enabled, setEnabled] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    api('/api/webui/config')
      .then((data) => {
        if (!cancelled) {
          setEnabled(Boolean(data.check_updates));
          setLoaded(true);
        }
      })
      .catch(() => {
        if (!cancelled) setLoaded(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  async function toggle(event) {
    const next = event.target.checked;
    setBusy(true);
    setError('');
    try {
      const data = await api('/api/webui/config', {
        method: 'PUT',
        body: { check_updates: next },
      });
      setEnabled(Boolean(data.check_updates));
      if (data.check_updates) {
        setStatus(await api('/api/update/check', { method: 'POST', body: {} }));
      } else {
        setStatus(null);
      }
      window.dispatchEvent(new CustomEvent('faf:update-setting-changed'));
    } catch (e) {
      setError(e.message || 'Could not save setting');
    } finally {
      setBusy(false);
    }
  }

  async function checkNow() {
    setBusy(true);
    setError('');
    try {
      setStatus(await api('/api/update/check', { method: 'POST', body: {} }));
      window.dispatchEvent(new CustomEvent('faf:update-setting-changed'));
    } catch (e) {
      setError(e.message || 'Check failed');
    } finally {
      setBusy(false);
    }
  }

  return (
    <Box sx={{ display: 'inline-flex', alignItems: 'center', gap: 1.5, flexWrap: 'wrap' }}>
      <Tooltip title="Off by default. When enabled, the Web UI backend checks GitHub Releases once every 24 hours (using ETag caching).">
        <FormControlLabel
          sx={{ m: 0, gap: 1 }}
          control={
            <Switch
              checked={enabled}
              disabled={!loaded || busy}
              onChange={toggle}
              slotProps={{ input: { 'aria-label': 'Check for updates' } }}
            />
          }
          label={
            <Typography variant="body2" color={error ? 'error' : 'text.secondary'} sx={{ whiteSpace: 'nowrap' }}>
              {error || 'Check for updates'}
            </Typography>
          }
        />
      </Tooltip>
      {enabled && (
        <Button size="small" variant="text" disabled={busy} onClick={checkNow} sx={{ minWidth: 0, px: 1 }}>
          Check now
        </Button>
      )}
      {enabled && status && !error && (
        <Typography variant="caption" color={status.error ? 'error' : 'text.secondary'}>
          {status.error
            ? status.error
            : status.update_available
              ? `${status.current_version} → ${status.latest_version}`
              : status.latest_version
                ? `Latest: ${status.latest_version} (running ${status.current_version})`
                : `Running ${status.current_version}`}
        </Typography>
      )}
    </Box>
  );
}

// Floating bottom-right badge shown ONLY when check_updates is enabled.
export function UpdateChip({ disabled, onInfo }) {
  const [info, setInfo] = useState(null);
  const [open, setOpen] = useState(false);
  const [checking, setChecking] = useState(false);
  const [recheckError, setRecheckError] = useState('');

  useEffect(() => {
    if (disabled) return undefined;
    let cancelled = false;
    const load = () => {
      api('/api/update')
        .then((data) => {
          if (!cancelled) {
            setInfo(data);
            onInfo?.(data);
          }
        })
        .catch(() => {});
    };
    load();
    const timer = setInterval(load, POLL_MS);
    window.addEventListener('faf:update-setting-changed', load);
    return () => {
      cancelled = true;
      clearInterval(timer);
      window.removeEventListener('faf:update-setting-changed', load);
    };
  }, [disabled, onInfo]);

  if (!info?.enabled) return null;
  const hasUpdate = Boolean(info.update_available && info.latest_version);
  const hasError = Boolean(info.error && !hasUpdate);
  if (!hasUpdate && !info.checked_at && !hasError) return null;

  const latestURL = info.latest_version
    ? (info.release_url || `https://github.com/Cheblan/faf/releases/tag/${info.latest_version}`)
    : '';
  const releaseURL = hasUpdate ? latestURL : '';

  async function recheck() {
    setChecking(true);
    setRecheckError('');
    try {
      const next = await api('/api/update/check', { method: 'POST', body: {} });
      setInfo(next);
      onInfo?.(next);
      window.dispatchEvent(new CustomEvent('faf:update-setting-changed'));
    } catch (e) {
      setRecheckError(e.message || 'Could not check for updates.');
    } finally {
      setChecking(false);
    }
  }

  return (
    <>
      {hasUpdate ? (
        <Chip
          icon={<SystemUpdateAltRounded />}
          label={`${info.latest_version} available`}
          color="primary"
          variant="filled"
          onClick={() => setOpen(true)}
          sx={{
            position: 'fixed',
            right: { xs: 14, sm: 20 },
            bottom: { xs: 'calc(76px + env(safe-area-inset-bottom))', sm: 20 },
            zIndex: (theme) => theme.zIndex.appBar + 1,
            height: 36,
            px: 1.75,
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 0.75,
            fontWeight: 600,
            borderRadius: '999px',
            border: '1px solid',
            borderColor: 'md.primary',
            boxShadow: '0 4px 14px rgb(0 0 0 / .24)',
            bgcolor: 'md.primary',
            color: 'md.onPrimary',
            '& .MuiChip-icon': { m: 0, fontSize: 17, display: 'block', color: 'inherit' },
            '& .MuiChip-label': { px: 0, py: 0, lineHeight: 1, display: 'inline-flex', alignItems: 'center' },
          }}
        />
      ) : (
        <Box
          sx={(theme) => {
            const c = theme.vars.palette.md;
            return {
              position: 'fixed',
              right: { xs: 14, sm: 20 },
              bottom: { xs: 'calc(76px + env(safe-area-inset-bottom))', sm: 18 },
              zIndex: theme.zIndex.appBar + 1,
              display: 'inline-flex',
              alignItems: 'center',
              gap: '9px',
              typography: 'caption',
              fontWeight: 500,
              lineHeight: 1,
              letterSpacing: '0.01em',
              color: hasError ? c.warning : c.onSurfaceVariant,
              ...(!hasError && theme.applyStyles('dark', { color: '#8a8a98' })),
              '& .status': {
                display: 'inline-flex',
                alignItems: 'center',
                gap: '5px',
                lineHeight: 1,
                userSelect: 'none',
              },
              '& .status svg': {
                fontSize: 15,
                margin: '0 -1px',
                display: 'block',
              },
              '& .sep': {
                display: 'inline-block',
                width: 3,
                height: 3,
                borderRadius: '50%',
                backgroundColor: 'currentColor',
                opacity: 0.45,
                flexShrink: 0,
              },
              '& .check-btn': {
                appearance: 'none',
                background: 'none',
                border: 0,
                padding: '4px 6px',
                margin: '-4px -6px',
                borderRadius: '6px',
                cursor: 'pointer',
                font: 'inherit',
                fontWeight: 500,
                lineHeight: 1,
                color: c.primary,
                transition: 'color 120ms ease, background-color 120ms ease',
                '&:hover': {
                  backgroundColor: mix(c.primary, 10),
                },
                '&:focus-visible': {
                  outline: `2px solid ${c.primary}`,
                  outlineOffset: 2,
                },
              },
            };
          }}
        >
          <span className="status">
            {hasError ? <WarningAmberRounded /> : <CheckCircleOutlineRounded />}
            <span>{hasError ? 'Update check failed' : 'Up to date'}</span>
          </span>
          <span className="sep" aria-hidden="true" />
          <button type="button" className="check-btn" onClick={() => { setRecheckError(''); setOpen(true); }}>
            {hasError ? 'Details' : 'Check now'}
          </button>
        </Box>
      )}
      {hasUpdate ? (
        <Dialog open={open} onClose={() => setOpen(false)} maxWidth="sm" fullWidth>
          <DialogTitle>Update available: {info.latest_version}</DialogTitle>
          <DialogContent sx={{ display: 'grid', gap: 2 }}>
            <Typography variant="body2" color="text.secondary">
              Running <Box component="span" sx={{ fontFamily: mono }}>{info.current_version}</Box>
              {' → '}
              <Box component="span" sx={{ fontFamily: mono, color: 'text.primary' }}>{info.latest_version}</Box>
            </Typography>
            {info.containerized ? (
              <Alert severity="info">
                Running inside a container. Pull or rebuild the image for tag <strong>{info.latest_version}</strong> and recreate the stack (e.g. <code>podman compose pull &amp;&amp; podman compose up -d</code>).
              </Alert>
            ) : (
              <Box sx={{ display: 'grid', gap: 1 }}>
                <Typography variant="body2">
                  Update using the tagged release installer (preserves profiles, models, and config; does not auto-restart running services):
                </Typography>
                <CopyBlock code={updateCommandDisplay(info.latest_version)} />
              </Box>
            )}
            <Link href={releaseURL} target="_blank" rel="noreferrer" sx={{ display: 'inline-flex', alignItems: 'center', gap: 0.5, width: 'fit-content' }}>
              View release notes <OpenInNewRounded sx={{ fontSize: 16 }} />
            </Link>
          </DialogContent>
          <DialogActions>
            <Button onClick={() => setOpen(false)}>Close</Button>
          </DialogActions>
        </Dialog>
      ) : (
        <Dialog open={open} onClose={() => setOpen(false)} maxWidth="xs" fullWidth>
          <DialogTitle>{hasError ? 'Update check failed' : 'Up to date'}</DialogTitle>
          <DialogContent sx={{ display: 'grid', gap: 1 }}>
            <Typography variant="body2" color="text.secondary">
              Running <Box component="span" sx={{ fontFamily: mono, color: 'text.primary', fontVariantNumeric: 'tabular-nums' }}>{info.current_version}</Box>
              {info.latest_version ? (
                <>
                  {' ('}
                  <Link
                    href={latestURL}
                    target="_blank"
                    rel="noreferrer"
                    underline="hover"
                    sx={{ color: 'md.info' }}
                  >
                    latest:{' '}
                    <Box component="span" sx={{ fontFamily: mono, fontVariantNumeric: 'tabular-nums' }}>
                      {info.latest_version}
                    </Box>
                  </Link>
                  {')'}
                </>
              ) : ''}.
            </Typography>
            {info.error ? (
              <Alert severity="warning">{info.error}</Alert>
            ) : (
              <Typography variant="body2">
                Really no updates, I&apos;m not hiding anything :)
              </Typography>
            )}
            {recheckError && <Alert severity="error">{recheckError}</Alert>}
          </DialogContent>
          <DialogActions>
            <Button disabled={checking} onClick={recheck}>Check again</Button>
            <Button onClick={() => setOpen(false)}>Close</Button>
          </DialogActions>
        </Dialog>
      )}
    </>
  );
}

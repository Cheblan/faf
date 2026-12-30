import ArchiveOutlined from '@mui/icons-material/ArchiveOutlined';
import BugReportOutlined from '@mui/icons-material/BugReportOutlined';
import CloseRounded from '@mui/icons-material/CloseRounded';
import ContentCopyRounded from '@mui/icons-material/ContentCopyRounded';
import DescriptionOutlined from '@mui/icons-material/DescriptionOutlined';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import FormControlLabel from '@mui/material/FormControlLabel';
import IconButton from '@mui/material/IconButton';
import Switch from '@mui/material/Switch';
import Typography from '@mui/material/Typography';
import { useEffect, useState } from 'react';

const INCLUDED = [
  'faf version, OS, CPU, RAM, GPU target, ROCm version, kernel flags and THP mode',
  'Supervisor / runtime state, active profile name and live engine metrics',
  'Local model inventory (directory names, status and sizes)',
  'Sanitized active profile configuration (api-key, tokens and secrets redacted)',
  'Recent warnings / errors (Markdown) and sampled engine log tail (.tar.gz)',
];

async function responseError(res) {
  const data = await res.json().catch(() => null);
  return data?.error || `Request failed (HTTP ${res.status}).`;
}

async function copyText(text, sourceEl) {
  if (window.isSecureContext && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback below.
    }
  }
  const container = sourceEl?.closest?.('[role="dialog"]') || document.body;
  const prevFocused = document.activeElement;
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.top = '-9999px';
  ta.style.left = '-9999px';
  ta.style.opacity = '0';
  container.appendChild(ta);
  ta.focus({ preventScroll: true });
  ta.select();
  ta.setSelectionRange(0, ta.value.length);
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } catch {
    ok = false;
  }
  container.removeChild(ta);
  if (prevFocused && typeof prevFocused.focus === 'function') {
    prevFocused.focus({ preventScroll: true });
  }
  return ok;
}

export default function DiagExport() {
  const [open, setOpen] = useState(false);
  const [redactHome, setRedactHome] = useState(true);
  const [busy, setBusy] = useState('');
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState('');
  const [cachedMd, setCachedMd] = useState({ url: '', text: null });

  const urlFor = (format) =>
    `/api/diag?format=${encodeURIComponent(format)}&redact_home=${redactHome ? '1' : '0'}`;
  const mdUrl = urlFor('md');

  useEffect(() => {
    if (!open) {
      setCachedMd({ url: '', text: null });
      return undefined;
    }
    const controller = new AbortController();
    fetch(mdUrl, { signal: AbortSignal.any([controller.signal, AbortSignal.timeout(15_000)]) })
      .then((res) => (res.ok ? res.text() : null))
      .then((text) => {
        if (!controller.signal.aborted && text != null) setCachedMd({ url: mdUrl, text });
      })
      .catch(() => {});
    return () => controller.abort();
  }, [open, mdUrl]);

  async function copyMarkdown(e) {
    const trigger = e?.currentTarget;
    setBusy('copy');
    setError('');
    try {
      let text = cachedMd.url === mdUrl ? cachedMd.text : null;
      if (text == null) {
        const res = await fetch(mdUrl, { signal: AbortSignal.timeout(15_000) });
        if (!res.ok) throw new Error(await responseError(res));
        text = await res.text();
        setCachedMd({ url: mdUrl, text });
      }
      const ok = await copyText(text, trigger);
      if (!ok) throw new Error('Could not copy to clipboard. Download the .md file instead.');
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (e) {
      setError(e.message || 'Could not copy diagnostic report.');
    } finally {
      setBusy('');
    }
  }

  async function download(format, filename) {
    setBusy(format);
    setError('');
    try {
      const res = await fetch(urlFor(format), { signal: AbortSignal.timeout(30_000) });
      if (!res.ok) throw new Error(await responseError(res));
      const blob = await res.blob();
      const href = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = href;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(href), 1000);
    } catch (e) {
      setError(e.message || 'Could not download diagnostic report.');
    } finally {
      setBusy('');
    }
  }

  return (
    <>
      <Button
        size="small"
        variant="outlined"
        startIcon={<BugReportOutlined />}
        onClick={() => { setError(''); setOpen(true); }}
      >
        Export diagnostics
      </Button>
      <Dialog open={open} onClose={busy ? undefined : () => setOpen(false)} maxWidth="sm" fullWidth>
        <DialogTitle sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', pr: 1.5 }}>
          <span>Export diagnostics</span>
          <IconButton aria-label="Close" size="small" disabled={Boolean(busy)} onClick={() => setOpen(false)}>
            <CloseRounded fontSize="small" />
          </IconButton>
        </DialogTitle>
        <DialogContent sx={{ display: 'grid', gap: 1.75, pb: 1, overflowY: 'visible' }}>
          <Typography variant="body2" color="text.secondary">
            Build a local snapshot ready to attach to a GitHub issue. Nothing is uploaded automatically and no outbound network requests are made.
          </Typography>
          <Box component="ul" sx={{ m: 0, pl: 2.25, display: 'grid', gap: 0.5, typography: 'body2' }}>
            {INCLUDED.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </Box>
          <FormControlLabel
            sx={{ m: 0, gap: 1.5 }}
            control={
              <Switch
                checked={redactHome}
                onChange={(e) => setRedactHome(e.target.checked)}
                slotProps={{ input: { 'aria-label': 'Redact home paths' } }}
              />
            }
            label={<Typography variant="body2">Redact home paths (<code>/home/[REDACTED]</code>)</Typography>}
          />
          {error && <Alert severity="error">{error}</Alert>}
        </DialogContent>
        <DialogActions sx={{ px: 3, pb: 2.5, pt: 2, flexWrap: 'wrap', gap: 1 }}>
          <Button
            variant="outlined"
            disabled={Boolean(busy)}
            startIcon={<ContentCopyRounded />}
            onClick={copyMarkdown}
            sx={{ px: 1.75 }}
          >
            {copied ? 'Copied' : 'Copy Markdown'}
          </Button>
          <Button
            variant="outlined"
            disabled={Boolean(busy)}
            startIcon={<DescriptionOutlined />}
            onClick={() => download('md', 'faf-diag.md')}
            sx={{ px: 1.75 }}
          >
            Download .md
          </Button>
          <Button
            variant="contained"
            disabled={Boolean(busy)}
            startIcon={<ArchiveOutlined />}
            onClick={() => download('tar.gz', 'faf-diag.tar.gz')}
            sx={{ px: 1.75 }}
          >
            Download .tar.gz
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
}

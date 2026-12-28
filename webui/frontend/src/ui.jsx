import CheckRounded from '@mui/icons-material/CheckRounded';
import CloseRounded from '@mui/icons-material/CloseRounded';
import ContentCopyRounded from '@mui/icons-material/ContentCopyRounded';
import InfoOutlined from '@mui/icons-material/InfoOutlined';
import SearchRounded from '@mui/icons-material/SearchRounded';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import ClickAwayListener from '@mui/material/ClickAwayListener';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import IconButton from '@mui/material/IconButton';
import InputBase from '@mui/material/InputBase';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useRef, useState } from 'react';
import { mono } from './theme.jsx';

/** For headings that screen readers need and sighted users get from the navigation. */
export const srOnly = { position: 'absolute', width: '1px', height: '1px', overflow: 'hidden', clip: 'rect(0 0 0 0)', whiteSpace: 'nowrap' };

/** Help behind an icon (M3 rich tooltip): hover, focus or tap opens it; Escape or a tap elsewhere closes it. */
export function Info({ label, children }) {
  const [open, setOpen] = useState(false);
  const content = useRef(null);

  // Keep keyboard focus on the trigger while reading long help.
  function scrollHelp(event) {
    const el = content.current;
    if (!open || !el || el.scrollHeight <= el.clientHeight) return;
    const page = el.clientHeight - 24;
    const delta = { ArrowDown: 40, ArrowUp: -40, PageDown: page, PageUp: -page }[event.key];
    if (!delta) return;
    event.preventDefault();
    el.scrollTop += delta;
  }

  return (
    <ClickAwayListener onClickAway={() => setOpen(false)}>
      <span>
        <Tooltip
          describeChild
          enterDelay={0}
          enterNextDelay={0}
          disableTouchListener
          open={open}
          onOpen={() => setOpen(true)}
          onClose={() => setOpen(false)}
          title={children}
          slotProps={{
            tooltip: {
              ref: content,
              sx: {
                maxWidth: 'min(440px, 100vw - 24px)',
                maxHeight: 'calc(50dvh - 40px)',
                mx: 1.5,
                overflowY: 'auto',
                overscrollBehavior: 'contain',
                p: 1.5,
                borderRadius: '12px',
                typography: 'body2',
                bgcolor: 'md.surfaceContainerHigh',
                color: 'md.onSurface',
                boxShadow: '0 4px 8px 3px rgb(0 0 0 / .15), 0 1px 3px rgb(0 0 0 / .3)',
              },
            },
          }}
        >
          <IconButton size="small" aria-label={label} onClick={() => setOpen(true)} onKeyDown={scrollHelp} sx={{ width: 28, height: 28 }}>
            <InfoOutlined sx={{ fontSize: 18 }} />
          </IconButton>
        </Tooltip>
      </span>
    </ClickAwayListener>
  );
}

/** M3 Expressive segmented list: 2px gaps, large outer and small inner corners. */
export const segmented = {
  listStyle: 'none',
  p: 0,
  m: 0,
  display: 'flex',
  flexDirection: 'column',
  gap: '2px',
  '& > li': { bgcolor: 'md.surfaceContainer', borderRadius: '4px', minWidth: 0 },
  '& > li:first-of-type': { borderTopLeftRadius: '16px', borderTopRightRadius: '16px' },
  '& > li:last-of-type': { borderBottomLeftRadius: '16px', borderBottomRightRadius: '16px' },
};

async function copyToClipboard(text, sourceEl) {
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

export function CopyBlock({ code, label }) {
  const [result, setResult] = useState(null);
  const copy = async (e) => {
    const ok = await copyToClipboard(code, e.currentTarget);
    setResult(ok);
    if (ok) setTimeout(() => setResult(null), 1500);
  };
  return (
    <Box sx={{ mt: 0.75, mb: 1.25 }}>
      {label && (
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.25 }}>
          {label}
        </Typography>
      )}
      <Box
        sx={{
          display: 'flex',
          alignItems: 'flex-start',
          gap: 1,
          p: 1.25,
          borderRadius: '10px',
          bgcolor: 'md.surfaceContainerHighest',
          color: 'md.onSurface',
          fontFamily: mono,
          fontSize: '0.75rem',
          lineHeight: 1.5,
        }}
      >
        <Box component="pre" sx={{ m: 0, flex: 1, overflow: 'auto', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', fontFamily: 'inherit' }}>
          {code}
        </Box>
        <Tooltip title={result ? 'Copied' : 'Copy'}>
          <IconButton onClick={copy} aria-label={`Copy ${label || 'command'}`} sx={{ width: 44, height: 44, m: -0.75 }}>
            {result ? <CheckRounded fontSize="small" /> : <ContentCopyRounded fontSize="small" />}
          </IconButton>
        </Tooltip>
      </Box>
      {result !== null && (
        <Typography role="status" variant="caption" sx={result ? srOnly : undefined}>
          {result ? 'Copied' : 'Could not copy. Select the text and copy it manually.'}
        </Typography>
      )}
    </Box>
  );
}

export function SearchField({ label, value, onChange, sx }) {
  const input = useRef(null);
  return (
    <InputBase
      inputRef={input}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      onKeyDown={(e) => {
        if (e.key !== 'Escape' || !value || e.nativeEvent.isComposing) return;
        e.stopPropagation();
        onChange('');
      }}
      placeholder={label}
      inputProps={{ 'aria-label': label, spellCheck: false }}
      startAdornment={<SearchRounded sx={{ mr: 1.5, color: 'md.onSurfaceVariant' }} />}
      endAdornment={
        value && (
          <IconButton size="small" aria-label="Clear filter" onClick={() => {
            onChange('');
            input.current?.focus();
          }}>
            <CloseRounded fontSize="small" />
          </IconButton>
        )
      }
      sx={{
        height: 48,
        pl: 2,
        pr: 1,
        borderRadius: '12px',
        bgcolor: 'md.surfaceContainerHigh',
        '&.Mui-focused': { outline: 2, outlineColor: 'md.primary', outlineStyle: 'solid' },
        ...sx,
      }}
    />
  );
}

export function ConfirmDialog({ request, onClose }) {
  const { title, body, confirm, danger, onConfirm } = request ?? {};
  return (
    <Dialog open={Boolean(request)} onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle>{title}</DialogTitle>
      <DialogContent>{body}</DialogContent>
      <DialogActions sx={{ flexWrap: 'wrap', '& > button': { px: { xs: 1.5, sm: 2.5 } } }}>
        <Button variant="text" onClick={onClose}>
          Cancel
        </Button>
        <Button
          variant="contained"
          color={danger ? 'error' : 'primary'}
          onClick={() => {
            onClose();
            onConfirm();
          }}
        >
          {confirm}
        </Button>
      </DialogActions>
    </Dialog>
  );
}

export function Empty({ icon: Icon, title, children }) {
  return (
    <Box sx={{ display: 'grid', justifyItems: 'center', textAlign: 'center', gap: 1.5, py: 5, px: 2, overflowWrap: 'anywhere' }}>
      <Box
        sx={{
          width: 72,
          height: 72,
          display: 'grid',
          placeItems: 'center',
          borderRadius: '16px',
          bgcolor: 'md.surfaceContainerHigh',
          color: 'md.onSurfaceVariant',
        }}
      >
        <Icon sx={{ fontSize: 32 }} />
      </Box>
      <Typography variant="h5" component="h2">
        {title}
      </Typography>
      {children && <Typography component="div" sx={{ color: 'md.onSurfaceVariant' }}>{children}</Typography>}
    </Box>
  );
}

// M3 Expressive wavy indicator, indeterminate: the engine does not report load progress.
const wave =
  "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='40' height='12' viewBox='0 0 40 12'%3E%3Cpath d='M-20 6Q-10 12 0 6T20 6T40 6T60 6' fill='none' stroke='black' stroke-width='4'/%3E%3C/svg%3E\")";

export function WavyProgress({ label }) {
  return (
    <Box
      role="progressbar"
      aria-label={label}
      sx={{
        height: 12,
        bgcolor: 'md.primary',
        maskImage: wave,
        maskRepeat: 'repeat-x',
        animation: 'wave 1s linear infinite',
        '@keyframes wave': { to: { maskPosition: '40px 0' } },
      }}
    />
  );
}

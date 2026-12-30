import CloseRounded from '@mui/icons-material/CloseRounded';
import LanOutlined from '@mui/icons-material/LanOutlined';
import OpenInNewRounded from '@mui/icons-material/OpenInNewRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import IconButton from '@mui/material/IconButton';
import MenuItem from '@mui/material/MenuItem';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import { useEffect, useRef, useState } from 'react';
import { mono } from './theme.jsx';
import { api } from './util.js';

const endpoint = '/api/webui/network';
const address = (host, port) => `${host.includes(':') ? '[' + host + ']' : host}:${port}`;
const local = (host) => /^(localhost|127(?:\.\d{1,3}){3}|::1)$/i.test(host.replace(/^\[|\]$/g, ''));
const wild = (host) => host === '0.0.0.0' || host === '::';

function confirmationURL(trial, mapped) {
  if (mapped || (local(trial.listen_host) && !local(window.location.hostname))) return null;
  const url = new URL('/confirm', window.location.href);
  const host = trial.listen_host;
  if (!wild(host)) {
    url.hostname = host.includes(':') ? '[' + host + ']' : host;
  } else if (local(url.hostname)) {
    url.hostname = host === '::' ? '[::1]' : '127.0.0.1';
  } else if ((host === '::' && /^\d+\./.test(url.hostname)) || (host === '0.0.0.0' && url.hostname.includes(':'))) {
    return null;
  }
  url.port = String(trial.listen_port);
  url.hash = trial.token;
  return url;
}

function NetworkDialog({ onClose, unsaved }) {
  const [network, setNetwork] = useState(null);
  const [host, setHost] = useState('');
  const [port, setPort] = useState('');
  const [trial, setTrial] = useState(null);
  const [seconds, setSeconds] = useState(0);
  const [otherDeadline, setOtherDeadline] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const content = useRef(null);
  const addressInput = useRef(null);
  const portInput = useRef(null);
  const openLink = useRef(null);

  function load() {
    setError('');
    setBusy(true);
    api(endpoint).then((data) => {
      setNetwork(data);
      setHost(data.listen_host);
      setPort(String(data.listen_port));
      if (data.remaining_ms > 0) {
        setOtherDeadline(Date.now() + data.remaining_ms);
        setSeconds(Math.ceil(data.remaining_ms / 1000));
      }
    }, (e) => setError(e.message)).finally(() => setBusy(false));
  }

  useEffect(load, []);
  useEffect(() => {
    if (content.current) content.current.scrollTop = 0;
    if (trial) (openLink.current ?? content.current)?.focus({ preventScroll: true });
  }, [error, trial]);

  useEffect(() => {
    const deadline = trial?.deadline || otherDeadline;
    if (!deadline) return undefined;
    let done = false;
    const tick = () => {
      const left = Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
      setSeconds(left);
      if (left === 0 && !done) {
        done = true;
        setTrial(null);
        setOtherDeadline(0);
        setMessage('Test ended. If you confirmed in the new tab, continue there. Otherwise your previous address still works.');
        load();
      }
    };
    tick();
    const timer = setInterval(tick, 250);
    return () => clearInterval(timer);
  }, [trial, otherDeadline]);

  const interfaces = network?.interfaces ?? [];
  const selected = interfaces.find((i) => i.address === host);
  const typedHost = host.trim();
  const unchanged = network && typedHost === network.listen_host && Number(port) === network.listen_port;
  const defaults = network && typedHost === network.default_listen_host && Number(port) === network.default_listen_port;
  const mapped = network && (window.location.protocol !== 'http:' || Number(window.location.port || 80) !== network.listen_port);
  const sharesPort = network && Number(port) === network.listen_port && (wild(typedHost) || wild(network.listen_host));
  const locked = Boolean(network?.locked);
  const unsavedList = Array.isArray(unsaved) ? unsaved : [];
  const hasUnsaved = Array.isArray(unsaved) ? unsaved.length > 0 : Boolean(unsaved);
  const cannotTest = locked || busy || unchanged || Boolean(otherDeadline) || hasUnsaved;

  function edit(h, p) {
    setHost(h);
    setPort(p);
    setError('');
    setMessage('');
  }

  async function test(event) {
    event.preventDefault();
    if (cannotTest || trial) return;
    if (!typedHost) return setError('Enter a listen address or choose an interface.');
    if (!/^\d+$/.test(port) || Number(port) < 1 || Number(port) > 65535) {
      return setError('Enter a port from 1 to 65535.');
    }
    setError('');
    setMessage('');
    setBusy(true);
    try {
      const data = await api(endpoint + '/preview', {
        method: 'POST', body: { listen_host: typedHost, listen_port: Number(port), use_defaults: defaults },
      });
      setSeconds(Math.ceil(data.timeout_ms / 1000));
      setTrial({ ...data, deadline: Date.now() + data.timeout_ms });
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function cancel(close) {
    if (busy) return;
    let stale = false;
    if (trial) {
      setBusy(true);
      try {
        await api(endpoint + '/cancel', { method: 'POST', body: { token: trial.token } });
        setTrial(null);
        setError('');
        setMessage('Test canceled. Your previous address is still active.');
      } catch (e) {
        if (e.status === 409) {
          stale = true;
          setTrial(null);
          setError('');
          if (!close) setMessage('This test is no longer active. Showing current network settings.');
        } else {
          setError(e.message);
          return;
        }
      } finally {
        setBusy(false);
      }
    }
    if (close) { onClose(); return; }
    if (stale) load();
  }

  const url = trial && confirmationURL(trial, mapped);
  return (
    <Dialog open onClose={() => cancel(true)} maxWidth="xs" fullWidth aria-labelledby="network-title"
      slotProps={{ paper: { sx: { m: { xs: 1.5, sm: 3 }, width: '100%', maxHeight: 'calc(100dvh - 24px)' } } }}>
      <DialogTitle id="network-title" sx={{ display: 'flex', alignItems: 'center', px: 2, py: 1.5, typography: 'h6' }}>
        Web UI network
        <IconButton aria-label="Close" onClick={() => cancel(true)} disabled={busy} sx={{ ml: 'auto' }}><CloseRounded /></IconButton>
      </DialogTitle>
      <DialogContent ref={content} tabIndex={-1} sx={{ px: 2, pb: 1, overflowWrap: 'anywhere' }}>
        {error && <Alert severity="error" sx={{ mb: 2 }}>
          {error}
          {sharesPort && !trial && (
            <Button color="inherit" onClick={() => { portInput.current?.focus(); portInput.current?.select(); }}>Choose another port</Button>
          )}
        </Alert>}
        {hasUnsaved && (
          <Alert severity="info" sx={{ mb: 2 }}>
            You have unsaved profile edits{unsavedList.length ? ` (${unsavedList.join(', ')})` : ''}. Save or discard them before testing a new Web UI address.
          </Alert>
        )}
        {otherDeadline > 0 && <Alert severity="info" role="status" sx={{ mb: 2 }}>A test is open in another tab. Confirm there or wait {seconds} s.</Alert>}
        {message && <Alert severity="info" role="status" sx={{ mb: 2 }}>{message}</Alert>}
        {!network && (busy ? <Typography role="status">Reading network settings…</Typography> : <Button onClick={load}>Try again</Button>)}
        {network && !trial && (
          <Box component="form" id="network-form" onSubmit={test} sx={{ display: 'grid', gap: 2, pt: 0.5, gridTemplateColumns: 'minmax(0, 1fr)' }}>
            <Typography variant="body2" color="md.onSurfaceVariant">
              Current address <Box component="span" sx={{ fontFamily: mono }}>{address(network.listen_host, network.listen_port)}</Box>
              <br />These settings only affect the control panel.
            </Typography>
            {locked && (
              <Alert severity="info" role="note">
                Running inside a container — listen address, interface, and port are locked. Change the port mapping in Compose or container run flags instead.
              </Alert>
            )}
            {network.interfaces_unavailable && !locked && <Alert severity="info">Cannot list interfaces. Enter an IP address below.</Alert>}
            <TextField select label="Network interface" size="small" fullWidth disabled={locked || busy}
              sx={{ '& .MuiSelect-select': { whiteSpace: 'normal', overflowWrap: 'anywhere' } }}
              value={selected || wild(host) ? host : 'manual'}
              onChange={(event) => edit(event.target.value === 'manual' ? '' : event.target.value, port)}
              helperText={selected ? 'Saves this IP address. It will not follow DHCP changes.' : undefined}>
              <MenuItem value="manual">Enter an address</MenuItem>
              <MenuItem value="0.0.0.0">All IPv4 interfaces</MenuItem>
              <MenuItem value="::">All IPv6 interfaces</MenuItem>
              {interfaces.map((i) => (
                <MenuItem key={i.name + i.address} value={i.address} sx={{ overflowWrap: 'anywhere', whiteSpace: 'normal' }}>
                  {i.name} · {i.address}
                </MenuItem>
              ))}
            </TextField>
            <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', sm: 'minmax(0, 1fr) 112px' }, gap: 2 }}>
              <TextField inputRef={addressInput} label="Listen address" size="small" value={host} disabled={locked || busy}
                onChange={(event) => edit(event.target.value, port)} autoComplete="off" />
              <TextField inputRef={portInput} label="Listen port" size="small" value={port} disabled={locked || busy}
                onChange={(event) => edit(host, event.target.value)} slotProps={{ htmlInput: { inputMode: 'numeric' } }} />
            </Box>
            {!locked && (local(typedHost) ? (
              <Typography variant="body2" color="md.onSurfaceVariant">
                Only the server itself can connect directly. From another device, use an SSH tunnel to the new port.
              </Typography>
            ) : (
              <Alert severity="warning" role="note">The panel has no password. Anyone with access can read API keys and control the engine. Use a trusted network.</Alert>
            ))}
            {!locked && (
              <Typography variant="body2" color="md.onSurfaceVariant">
                Test the new address and confirm there within 30 seconds. Otherwise faf keeps the current address.
              </Typography>
            )}
            {!locked && mapped && <Alert severity="info" role="note">Your browser uses a different port or a proxy. Set up forwarding for the new port before testing. In Compose, change the host port in the port mapping.</Alert>}
          </Box>
        )}
        {trial && (
          <Box sx={{ display: 'grid', gap: 1.5 }}>
            <Typography variant="subtitle1" role="status">Open the new address in another tab</Typography>
            <Typography variant="body2" sx={{ fontFamily: mono }}>{url?.origin ?? address(trial.listen_host, trial.listen_port)}</Typography>
            <Typography variant="body2">Choose <strong>Keep this address</strong> there within <strong>{seconds} s</strong>. If you cannot connect, return here. Your previous address stays active until you confirm.</Typography>
            {local(trial.listen_host) && !local(window.location.hostname) && (
              <Alert severity="warning">On a remote device, forward the new port over SSH before opening this link.</Alert>
            )}
            {url && (
              <Button ref={openLink} component="a" href={url.href} target="_blank" rel="noopener noreferrer" variant="contained" endIcon={<OpenInNewRounded />} sx={{ minHeight: 44 }}>
                Open new address
              </Button>
            )}
            <Box component="details" open={!url}>
              <Typography component="summary" variant="body2" sx={{ cursor: 'pointer', display: 'list-item', py: 1.5 }}>
                Forwarded port or SSH tunnel
              </Typography>
              <Typography variant="body2" sx={{ mb: 1.5 }}>
                Append this one-time path to the browser address that forwards to the new port. Keep it private.
              </Typography>
              <TextField fullWidth size="small" label="Confirmation path" value={'/confirm#' + trial.token}
                slotProps={{ input: { readOnly: true } }} onFocus={(event) => event.target.select()} />
            </Box>
          </Box>
        )}
      </DialogContent>
      {network && (
        <DialogActions sx={{ p: 1.5, flexWrap: 'wrap', gap: 1, '& > :not(style) ~ :not(style)': { ml: 0 }, '& .MuiButton-root': { minHeight: 44, px: 1.5 } }}>
          {trial ? (
            <Button disabled={busy} onClick={() => cancel(false)}>Cancel test</Button>
          ) : (
            <>
              <Button disabled={locked || busy || defaults} onClick={() => {
                edit(network.default_listen_host, String(network.default_listen_port));
                addressInput.current?.focus();
              }}>Use defaults</Button>
              <Button
                disabled={cannotTest}
                title={hasUnsaved ? 'Save or discard unsaved profile edits first' : undefined}
                variant="contained"
                type="submit"
                form="network-form"
              >
                Test address
              </Button>
            </>
          )}
        </DialogActions>
      )}
    </Dialog>
  );
}

export default function NetworkSettings({ unsaved }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button size="small" variant="outlined" startIcon={<LanOutlined />} onClick={() => setOpen(true)}
        sx={{ minHeight: 44, borderRadius: '10px', textTransform: 'none' }}>
        Web UI network
      </Button>
      {open && <NetworkDialog unsaved={unsaved} onClose={() => setOpen(false)} />}
    </>
  );
}

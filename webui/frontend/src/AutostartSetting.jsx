import FormControlLabel from '@mui/material/FormControlLabel';
import Switch from '@mui/material/Switch';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useEffect, useState } from 'react';
import { api } from './util.js';

export default function AutostartSetting() {
  const [enabled, setEnabled] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    api('/api/webui/config')
      .then((data) => {
        if (!cancelled) {
          setEnabled(Boolean(data.autostart_on_boot));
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
        body: { autostart_on_boot: next },
      });
      setEnabled(Boolean(data.autostart_on_boot));
    } catch (e) {
      setError(e.message || 'Could not save setting');
    } finally {
      setBusy(false);
    }
  }

  return (
    <Tooltip title="When enabled, faf-supervisor automatically loads the last active profile when it starts or restarts (if its weights file exists). Off by default.">
      <FormControlLabel
        sx={{ ml: 0, mr: 0.5 }}
        control={
          <Switch
            size="small"
            checked={enabled}
            disabled={!loaded || busy}
            onChange={toggle}
            slotProps={{ input: { 'aria-label': 'Auto-start active profile on restart' } }}
          />
        }
        label={
          <Typography variant="body2" color={error ? 'error' : 'text.secondary'} sx={{ whiteSpace: 'nowrap' }}>
            {error || 'Auto-start on restart'}
          </Typography>
        }
      />
    </Tooltip>
  );
}

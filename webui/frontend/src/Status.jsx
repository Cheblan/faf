import AddchartRounded from '@mui/icons-material/AddchartRounded';
import CheckRounded from '@mui/icons-material/CheckRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import FormControlLabel from '@mui/material/FormControlLabel';
import IconButton from '@mui/material/IconButton';
import Switch from '@mui/material/Switch';
import Table from '@mui/material/Table';
import TableBody from '@mui/material/TableBody';
import TableCell from '@mui/material/TableCell';
import TableHead from '@mui/material/TableHead';
import TableRow from '@mui/material/TableRow';
import Typography from '@mui/material/Typography';
import { Fragment, useEffect, useRef, useState } from 'react';
import Charts, { isNoisyMetric, useCharts } from './Charts.jsx';
import MemoryBar, { useMemory } from './MemoryBar.jsx';
import { cardSurface, mono } from './theme.jsx';
import { Info, SearchField, segmented, srOnly } from './ui.jsx';
import { count, duration } from './util.js';

const sampleKey = (m) => {
  const tags = Object.entries(m.labels).map(([k, v]) => `${k}="${v}"`).join(',');
  return tags ? `${m.name}{${tags}}` : m.name;
};

// Long names wrap after an underscore, not mid-word.
const breakable = (name) => name.split(/(?<=_)/).map((part, i) => <Fragment key={i}>{part}<wbr /></Fragment>);

// Histogram samples are counters too.
const isCounter = (name, type) =>
  type[name] === 'counter' || (/_(bucket|sum|count)$/.test(name) && type[name.replace(/_(bucket|sum|count)$/, '')] === 'histogram');

/** M3 linear indicator: gap between active part and track, stop dot at the end. */
function Meter({ fraction, label }) {
  const percent = Math.min(100, Math.max(0, fraction * 100));
  return (
    <Box
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(percent)}
      sx={{ display: 'flex', gap: '4px', height: 8 }}
    >
      {percent > 0 && <Box sx={{ width: `${percent}%`, minWidth: 8, borderRadius: '4px', bgcolor: 'md.secondary' }} />}
      <Box
        sx={{
          flex: 1,
          position: 'relative',
          borderRadius: '4px',
          bgcolor: 'md.surfaceContainerHigh',
          '&::after': { content: '""', position: 'absolute', right: 2, top: 2, width: 4, height: 4, borderRadius: '50%', bgcolor: 'md.secondary' },
        }}
      />
    </Box>
  );
}

function Metrics({ samples, help, charts }) {
  const [filter, setFilter] = useState('');
  const [showBuckets, setShowBuckets] = useState(false);
  const needle = filter.trim().toLowerCase();
  const counts = {};
  for (const m of samples) counts[m.name] = (counts[m.name] ?? 0) + 1;
  const rows = samples.filter(
    (m) => (showBuckets || !isNoisyMetric(m.name)) && (!needle || `${m.key} ${help[m.name] ?? ''}`.toLowerCase().includes(needle)),
  );

  return (
    <Box component="section" aria-labelledby="metrics-heading">
      <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr auto', md: '1fr auto minmax(0, 22rem)' }, alignItems: 'center', gap: 1.5, mb: 1 }}>
        <Typography id="metrics-heading" variant="h6" component="h3" sx={{ px: 0.5 }}>
          Metrics
        </Typography>
        <FormControlLabel
          control={<Switch checked={showBuckets} onChange={(e) => setShowBuckets(e.target.checked)} />}
          label="Show buckets"
          sx={{ m: 0, gap: 1, '& .MuiFormControlLabel-label': { fontSize: '0.875rem', color: 'md.onSurfaceVariant' } }}
        />
        <SearchField label="Filter metrics" value={filter} onChange={setFilter} sx={{ gridColumn: { xs: '1 / -1', md: 'auto' }, minWidth: 0 }} />
      </Box>
      <Box sx={[cardSurface('neutral'), { borderRadius: '20px', overflow: 'hidden' }]}>
        <Table size="small" sx={{ tableLayout: 'fixed', '& tr:last-of-type td': { border: 0 }, '& td': { py: 0.25, overflowWrap: 'anywhere' } }}>
          <TableHead>
            <TableRow>
              <TableCell sx={{ px: { xs: 1, sm: 2 } }}>Metric</TableCell>
              <TableCell align="right" sx={{ width: { xs: 112, sm: 160 }, px: { xs: 0.5, sm: 2 } }}>
                Value
              </TableCell>
              <TableCell sx={{ width: { xs: 44, sm: 56 }, px: { xs: 0.5, sm: 1 } }}>
                <Box component="span" sx={srOnly}>
                  Chart
                </Box>
              </TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {rows.map((m) => {
              const grouped = counts[m.name] > 1 && !isNoisyMetric(m.name);
              const targetId = grouped ? `group:${m.name}` : m.key;
              const charted = charts.has(targetId);
              const label = charted ? `Remove chart ${targetId}` : grouped ? `Chart all ${m.name} series` : `Chart ${m.key}`;
              return (
                <TableRow key={m.key}>
                  <TableCell sx={{ px: { xs: 1, sm: 2 } }}>
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, minHeight: 32, fontFamily: mono, fontSize: '0.8125rem' }}>
                      <Box component="span" sx={{ minWidth: 0 }}>
                        {breakable(m.name)}
                        <Box component="span" sx={{ color: 'md.onSurfaceVariant' }}>
                          {m.key.slice(m.name.length)}
                        </Box>
                      </Box>
                      {help[m.name] && <Info label={`About ${m.name}`}>{help[m.name]}</Info>}
                    </Box>
                  </TableCell>
                  <TableCell align="right" sx={{ fontVariantNumeric: 'tabular-nums', px: { xs: 0.5, sm: 2 } }}>
                    {count(m.value)}
                  </TableCell>
                  <TableCell sx={{ px: { xs: 0.5, sm: 1 } }}>
                    <IconButton
                      size="small"
                      aria-label={label}
                      aria-pressed={charted}
                      title={label}
                      onClick={() => (charted ? charts.remove(targetId) : charts.add(grouped ? targetId : { key: m.key, rate: m.rate }))}
                      sx={charted ? { '&, &:hover': { bgcolor: 'md.secondaryContainer' }, color: 'md.onSecondaryContainer' } : null}
                    >
                      {charted ? <CheckRounded sx={{ fontSize: 18 }} /> : <AddchartRounded sx={{ fontSize: 18 }} />}
                    </IconButton>
                  </TableCell>
                </TableRow>
              );
            })}
            {!rows.length && (
              <TableRow>
                <TableCell colSpan={3}>No matching metrics</TableCell>
              </TableRow>
            )}
          </TableBody>
        </Table>
      </Box>
    </Box>
  );
}

export default function Status({ active, data, offline, metrics = { metrics: null, help: {}, type: {} }, metricsError = null }) {
  const charts = useCharts();
  const { memory } = useMemory(active && !offline, 2000);
  const [resettingSlot, setResettingSlot] = useState(null);
  const [confirmSlot, setConfirmSlot] = useState(null);
  const confirmTimerRef = useRef(null);
  const [resetError, setResetError] = useState(null);
  const error = metricsError || resetError;
  const clearConfirm = () => {
    if (confirmTimerRef.current != null) {
      clearTimeout(confirmTimerRef.current);
      confirmTimerRef.current = null;
    }
    setConfirmSlot(null);
  };
  useEffect(() => () => {
    if (confirmTimerRef.current != null) clearTimeout(confirmTimerRef.current);
  }, []);
  const handleFlushClick = (idx) => {
    if (confirmSlot !== idx) {
      clearConfirm();
      setConfirmSlot(idx);
      confirmTimerRef.current = setTimeout(() => {
        confirmTimerRef.current = null;
        setConfirmSlot(null);
      }, 4000);
      return;
    }
    clearConfirm();
    resetSlot(idx);
  };
  const resetSlot = async (idx) => {
    setResettingSlot(idx);
    setResetError(null);
    try {
      const res = await fetch(`/api/slots/${idx}/reset`, { method: 'POST', headers: { 'Content-Type': 'application/json' } });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        setResetError(body?.error || `Failed to flush slot ${idx} (HTTP ${res.status})`);
      }
    } catch (e) {
      setResetError(`Failed to flush slot ${idx}: ${e.message}`);
    } finally {
      setResettingSlot(null);
    }
  };

  if (!active) return null;

  const health = data?.health;
  const hasHealth = Boolean(health && (health.status === 'ok' || health.slots != null));
  const slots = hasHealth ? (health.slot_states ?? []) : [];
  const samples = (metrics.metrics ?? []).map((m) => {
    const key = sampleKey(m);
    return { ...m, key, rate: isCounter(m.name, metrics.type ?? {}) };
  });
  const engineStatus = data?.engine?.status;
  const noService = Boolean(data && ['missing', 'unavailable'].includes(engineStatus));
  const showEmptyState = !hasHealth && !offline && Boolean(data) && (noService || (engineStatus === 'stopped' && !samples.length));
  const facts = hasHealth && [
    ['Busy slots', health.busy_slots != null && health.slots != null ? `${health.busy_slots} of ${health.slots}` : '—'],
    ['Queued', health.queued != null ? count(health.queued) : '—'],
    ['Live tokens', health.live_tokens != null ? count(health.live_tokens) : '—'],
    ['Context per slot', health.context_length != null ? count(health.context_length) : '—'],
    ['Idle for', health.busy || health.idle_seconds == null ? '—' : duration(health.idle_seconds)],
    ['Vision', health.vision?.enabled ? 'On' : 'Off'],
    ['Backend', health.backend || '—'],
  ];

  return (
    <Box component="section" aria-labelledby="status-heading" sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
      <Typography id="status-heading" component="h2" sx={srOnly}>
        Status
      </Typography>
      {error && !offline && <Alert severity="error">{error}</Alert>}
      {health?.error && <Alert severity="error">{health.error}</Alert>}
      {health?.degraded && <Alert severity="warning">{health.degraded}</Alert>}

      {memory && !offline && <MemoryBar memory={memory} />}

      {!hasHealth && !offline && !data && (
        <Typography role="status" sx={{ px: 0.5, color: 'md.onSurfaceVariant' }}>
          Loading…
        </Typography>
      )}
      {!hasHealth && !offline && ['starting', 'running'].includes(engineStatus) && (
        <Typography role="status" sx={{ px: 0.5, color: 'md.onSurfaceVariant' }}>
          {engineStatus === 'starting' ? 'Waiting for the engine' : 'No live status'}
        </Typography>
      )}

      {showEmptyState && (
        <Box sx={[cardSurface('neutral'), { p: 3, borderRadius: '20px', textAlign: 'center' }]}>
          <Typography variant="body1" sx={{ color: 'md.onSurfaceVariant' }}>
            Engine service is not running — start a model or run Setup to view live metrics
          </Typography>
        </Box>
      )}

      {hasHealth && (
        <>
          <Box
            component="dl"
            sx={[
              cardSurface('neutral'),
              {
                display: 'grid',
                gridTemplateColumns: { xs: 'repeat(2, minmax(0, 1fr))', sm: 'repeat(3, minmax(0, 1fr))', md: 'repeat(6, minmax(0, 1fr))' },
                gap: 1.5,
                m: 0,
                px: 2.5,
                py: 2,
                borderRadius: '20px',
              },
            ]}
          >
            {facts.map(([term, value]) => (
              <Box key={term} sx={{ gridColumn: term === 'Backend' ? '1 / -1' : 'auto' }}>
                <Typography variant="caption" component="dt" sx={{ color: 'md.onSurfaceVariant' }}>
                  {term}
                </Typography>
                <Box component="dd" sx={{ m: 0, fontWeight: 600, fontVariantNumeric: 'tabular-nums', overflowWrap: 'anywhere' }}>
                  {term === 'Backend' && typeof value === 'string'
                    ? value.split(/(?<=,)/).map((part, i) => (
                        <Fragment key={i}>
                          {part}
                          <wbr />
                        </Fragment>
                      ))
                    : value}
                </Box>
              </Box>
            ))}
          </Box>

          <Box component="section" aria-labelledby="slots-heading">
            <Typography id="slots-heading" component="h3" sx={srOnly}>
              Slots
            </Typography>
            <Box component="ul" sx={segmented}>
              {slots.map((slot, i) => {
                const fraction = health.context_length > 0 && slot.live_tokens != null ? slot.live_tokens / health.context_length : 0;
                return (
                  <Box component="li" key={i}>
                    <Box
                      sx={{
                        display: 'grid',
                        gridTemplateColumns: { xs: 'auto minmax(0, 1fr)', md: '64px 160px minmax(0, 1fr) auto auto' },
                        alignItems: 'center',
                        columnGap: 2,
                        rowGap: 0.5,
                        px: 2,
                        py: 1,
                        fontVariantNumeric: 'tabular-nums',
                      }}
                    >
                      <Typography variant="subtitle2">Slot {i}</Typography>
                      <Typography sx={{ textAlign: { xs: 'right', md: 'left' }, fontWeight: slot.request ? 700 : 400, overflowWrap: 'anywhere' }}>
                        {slot.request ? `Request ${slot.request}` : 'Idle'}
                      </Typography>
                      <Box sx={{ gridColumn: { xs: '1 / -1', md: 'auto' } }}>
                        <Meter fraction={fraction} label={`Slot ${i} context used`} />
                      </Box>
                      <Typography sx={{ gridColumn: { xs: '1 / -1', md: 'auto' }, textAlign: 'right' }}>
                        {slot.live_tokens != null ? `${count(slot.live_tokens)} tokens, ${Math.round(fraction * 100)}%` : '—'}
                      </Typography>
                      {(() => {
                        const flushDisabled = Boolean(slot.busy || slot.request || !(slot.live_tokens > 0) || resettingSlot === i || offline);
                        const armed = !flushDisabled && confirmSlot === i;
                        return (
                          <Button
                            size="small"
                            variant={armed ? 'contained' : 'outlined'}
                            color={armed ? 'error' : 'primary'}
                            disabled={flushDisabled}
                            onClick={() => handleFlushClick(i)}
                            onBlur={() => {
                              if (confirmSlot === i) clearConfirm();
                            }}
                            onKeyDown={(e) => {
                              if (e.key === 'Escape' && confirmSlot === i) {
                                e.stopPropagation();
                                clearConfirm();
                              }
                            }}
                            aria-label={armed ? `Confirm flush slot ${i}` : `Flush slot ${i}`}
                            sx={{ justifySelf: 'end', minWidth: 96, whiteSpace: 'nowrap' }}
                          >
                            {resettingSlot === i ? '…' : armed ? 'Confirm?' : 'Flush slot'}
                          </Button>
                        );
                      })()}
                    </Box>
                  </Box>
                );
              })}
            </Box>
          </Box>
        </>
      )}

      {/* Keep history charts mounted even when stopped so the 6-hour metric history stays visible. */}
      {Boolean(data) && !offline && !noService && <Charts state={charts} available={samples.map(({ key, rate }) => ({ key, rate }))} active={!offline} />}

      {metrics.metrics && hasHealth && <Metrics samples={samples} help={metrics.help} charts={charts} />}
    </Box>
  );
}

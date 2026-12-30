import ArticleOutlined from '@mui/icons-material/ArticleOutlined';
import ArticleRounded from '@mui/icons-material/ArticleRounded';
import BrightnessAutoRounded from '@mui/icons-material/BrightnessAutoRounded';
import CloseRounded from '@mui/icons-material/CloseRounded';
import CloudOffRounded from '@mui/icons-material/CloudOffRounded';
import DarkModeRounded from '@mui/icons-material/DarkModeRounded';
import LightModeRounded from '@mui/icons-material/LightModeRounded';
import MonitorHeartOutlined from '@mui/icons-material/MonitorHeartOutlined';
import MonitorHeartRounded from '@mui/icons-material/MonitorHeartRounded';
import RestartAltRounded from '@mui/icons-material/RestartAltRounded';
import TuneRounded from '@mui/icons-material/TuneRounded';
import ViewInArOutlined from '@mui/icons-material/ViewInArOutlined';
import ViewInArRounded from '@mui/icons-material/ViewInArRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import ButtonBase from '@mui/material/ButtonBase';
import IconButton from '@mui/material/IconButton';
import Snackbar from '@mui/material/Snackbar';
import { useColorScheme } from '@mui/material/styles';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useEffect, useRef, useState } from 'react';
import { useDownloads } from './Downloads.jsx';
import EngineSummary from './EngineSummary.jsx';
import LafMark, { extractDecodeTelemetry, LafProvider, useLafInfo } from './LafMark.jsx';
import Logs from './Logs.jsx';
import Models from './Models.jsx';
import Settings from './Settings.jsx';
import SetupWizard from './SetupWizard.jsx';
import Status from './Status.jsx';
import { cardSurface, ease, mono } from './theme.jsx';
import { ConfirmDialog, CopyBlock, Empty } from './ui.jsx';
import { UpdateChip } from './UpdateCheck.jsx';
import { api, gib, profileBytes, usePoll } from './util.js';

const PAGES = [
  ['models', 'Models', ViewInArOutlined, ViewInArRounded],
  ['settings', 'Settings', TuneRounded, TuneRounded],
  ['status', 'Status', MonitorHeartOutlined, MonitorHeartRounded],
  ['logs', 'Logs', ArticleOutlined, ArticleRounded],
];

const readPage = () => PAGES.find(([id]) => id === location.hash.slice(1))?.[0] ?? 'models';

function Destinations({ page, downloads }) {
  return PAGES.map(([id, label, Icon, ActiveIcon]) => {
    const selected = id === page;
    const progress = id === 'models' && downloads.running;
    return (
      <ButtonBase
        key={id}
        component="a"
        href={`#${id}`}
        aria-current={selected ? 'page' : undefined}
        aria-description={progress ? `${downloads.phase} ${downloads.percent}%` : undefined}
        sx={{
          flex: { xs: 1, sm: 'none' },
          flexDirection: 'column',
          gap: 0.5,
          width: { sm: '100%' },
          py: 0.75,
          borderRadius: '16px',
          typography: 'overline',
          fontWeight: selected ? 700 : 500,
          color: selected ? 'md.onSurface' : 'md.onSurfaceVariant',
          '&::after': { display: 'none' },
          '@media (hover: hover)': { '&:hover .indicator::after': { opacity: 0.08 } },
        }}
      >
        <Box
          className="indicator"
          sx={{
            position: 'relative',
            width: 56,
            height: 32,
            display: 'grid',
            placeItems: 'center',
            borderRadius: '16px',
            color: selected ? 'md.onPrimaryContainer' : 'inherit',
            '&::before': {
              content: '""',
              position: 'absolute',
              inset: 0,
              borderRadius: 'inherit',
              bgcolor: 'md.primaryContainer',
              transform: selected ? 'none' : 'scaleX(.4)',
              opacity: selected ? 1 : 0,
              '@media (prefers-reduced-motion: no-preference)': {
                transition: `transform 220ms ${ease}, opacity 150ms`,
              },
            },
            '&::after': { content: '""', position: 'absolute', inset: 0, borderRadius: 'inherit', bgcolor: 'currentColor', opacity: 0 },
            '& svg': { position: 'relative' },
          }}
        >
          {selected ? <ActiveIcon /> : <Icon />}
          {progress && (
            <Box
              component="span"
              aria-hidden
              sx={{
                position: 'absolute', top: -4, right: -6, px: 0.75, borderRadius: '10px',
                typography: 'caption', fontWeight: 700, fontVariantNumeric: 'tabular-nums',
                bgcolor: 'md.info', color: 'md.onInfo',
              }}
            >
              {downloads.percent}%
            </Box>
          )}
        </Box>
        {label}
      </ButtonBase>
    );
  });
}

function ThemeToggle({ placement = 'top' }) {
  const { mode, setMode } = useColorScheme();
  const [next, Icon] = {
    system: ['light', BrightnessAutoRounded],
    light: ['dark', LightModeRounded],
    dark: ['system', DarkModeRounded],
  }[mode ?? 'system'];
  const label = `Theme: ${mode ?? 'system'}. Switch to ${next}`;
  return (
    <Tooltip title={label} placement={placement}>
      <IconButton aria-label={label} onClick={() => setMode(next)} sx={{ color: 'md.onSurfaceVariant' }}>
        <Icon />
      </IconButton>
    </Tooltip>
  );
}

function BrandWordmark() {
  const laf = useLafInfo();
  const live = laf?.liveRate > 0.1;
  return (
    <Box sx={{ mt: 0.75, textAlign: 'center' }}>
      <Typography variant="caption" component="div" sx={{ fontWeight: 700, letterSpacing: '0.02em', lineHeight: 1.2 }}>
        faf
      </Typography>
      {live && (
        <Typography
          variant="caption"
          component="div"
          sx={{
            fontSize: '0.625rem',
            lineHeight: 1.2,
            color: 'md.onSurfaceVariant',
            fontVariantNumeric: 'tabular-nums',
          }}
        >
          {Math.round(laf.liveRate)} tok/s
        </Typography>
      )}
    </Box>
  );
}

function ClientHelp({ model, localURL }) {
  const ablitModel = `${model}-ablit`;
  const request = {
    model,
    messages: [{ role: 'user', content: 'Reply with OK.' }],
    max_tokens: 64,
    reasoning_effort: 'none',
  };
  return (
    <Box
      component="details"
      sx={[
        cardSurface('neutral'),
        {
          px: 2.25,
          borderRadius: '18px',
          overflowWrap: 'anywhere',
          '& > summary': {
            listStyle: 'none',
            display: 'flex',
            alignItems: 'center',
            gap: 1,
            cursor: 'pointer',
            py: 1.5,
            '&::-webkit-details-marker': { display: 'none' },
            '&::before': {
              content: '"▸"',
              color: 'md.tertiary',
              fontSize: '0.85rem',
              transition: 'transform 150ms',
            },
          },
          '&[open] > summary::before': { transform: 'rotate(90deg)' },
        },
      ]}
    >
      <Typography component="summary" variant="subtitle2">
        Connect a client
      </Typography>
      <Box sx={{ pb: 1.5 }}>
        <Typography variant="body2" color="md.onSurfaceVariant" sx={{ mb: 1 }}>
          {localURL
            ? 'Use this base URL on the engine host. From another computer, use the address and port of your tunnel or proxy.'
            : 'Use the published engine address followed by /v1 in your OpenAI-compatible client.'}
          {' '}Enter your API key if the server requires one. Both model IDs share the same loaded weights with isolated prompt caches.
        </Typography>
        {localURL && <CopyBlock label="Local API base URL" code={localURL} />}
        <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', sm: '1fr 1fr' }, gap: 1.5 }}>
          <CopyBlock label="Model ID" code={model} />
          <CopyBlock label="Model ID (uncensored)" code={ablitModel} />
        </Box>
        <CopyBlock label="Request body for POST /v1/chat/completions" code={JSON.stringify(request, null, 2)} />
      </Box>
    </Box>
  );
}

export default function App() {
  const [page, setPage] = useState(readPage);
  const [data, setData] = useState(null);
  const [offline, setOffline] = useState(null);
  const [logs, setLogs] = useState(null);
  const [logError, setLogError] = useState(null);
  const [metrics, setMetrics] = useState({ metrics: null, help: {}, type: {} });
  const [metricsError, setMetricsError] = useState(null);
  const [lafTelemetry, setLafTelemetry] = useState({ totalTokens: null, reportedRate: null, seq: 0 });
  const [pending, setPending] = useState(null);
  const [selected, setSelected] = useState(null);
  const [question, setQuestion] = useState(null);
  const [toast, setToast] = useState({ open: false, message: '' });
  const [webuiConfig, setWebuiConfig] = useState(null);
  const [configError, setConfigError] = useState(null);
  const [wizardPaths, setWizardPaths] = useState({});
  const [pathsVersion, setPathsVersion] = useState(0);
  const [setupState, setSetupState] = useState({ open: false, step: 0 });
  const [updateInfo, setUpdateInfo] = useState(null);
  const autoOpenedSetup = useRef(false);
  const notify = (message) => setToast({ open: true, message });
  const notifySettings = (message) => {
    if (readPage() === 'settings') setToast({ open: true, message, local: true });
  };
  const dismiss = () => setToast((t) => ({ ...t, open: false }));

  function loadWebuiConfig() {
    api('/api/webui/config').then(
      (cfg) => {
        setConfigError(null);
        setWebuiConfig(cfg);
        if (!cfg.setup_done && !autoOpenedSetup.current) {
          autoOpenedSetup.current = true;
          setSetupState({ open: true, step: 0 });
        }
      },
      (e) => {
        setConfigError(e.message || 'Could not load Web UI configuration.');
      },
    );
  }

  useEffect(() => {
    loadWebuiConfig();
  }, []);

  const markSetupDone = () => {
    if (!webuiConfig || webuiConfig.setup_done) return;
    api('/api/webui/config', { method: 'PUT', body: { setup_done: true } })
      .then((cfg) => {
        setConfigError(null);
        setWebuiConfig(cfg);
      })
      .catch((e) => {
        notify(e.message || 'Could not save setup status.');
      });
  };

  useEffect(() => {
    if (!setupState.open) return;
    api('/api/paths').then(setWizardPaths, () => {});
  }, [setupState.open, pathsVersion]);

  const openSetup = (step = 0) => setSetupState({ open: true, step });
  const handleConfigSaved = (next) => {
    setWebuiConfig(next);
    setPathsVersion((v) => v + 1);
  };

  useEffect(() => {
    const sync = () => {
      setPage(readPage());
      setToast((t) => (t.local ? { ...t, open: false } : t));
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', sync);
    return () => window.removeEventListener('hashchange', sync);
  }, []);

  const status = data?.engine.status;
  const go = (id) => {
    location.hash = id;
  };

  const stateVersion = useRef(0);
  async function refresh() {
    const current = ++stateVersion.current;
    try {
      const next = await api('/api/state');
      if (current !== stateVersion.current) return;
      setData(next);
      setOffline(null);
    } catch (e) {
      if (current === stateVersion.current) setOffline(e.message);
    }
  }
  usePoll(refresh, status === 'starting' || status === 'stopping' ? 1000 : 2000);
  const downloads = useDownloads({ data, disabled: offline || !data, active: page === 'models', refresh, notify, onStarted: markSetupDone });

  // Single shared /api/metrics poll: drives Status charts AND Laf's eyes without duplicate requests.
  const pollMetrics = !offline && (page === 'status' || status === 'running');
  usePoll(
    async () => {
      try {
        const next = await api('/api/metrics');
        setMetrics(next);
        setMetricsError(null);
        const extracted = extractDecodeTelemetry(next);
        setLafTelemetry((prev) => ({ ...extracted, seq: prev.seq + 1 }));
      } catch (e) {
        setMetricsError(e.message);
      }
    },
    status === 'running' ? 1500 : 2000,
    pollMetrics,
  );

  usePoll(
    async () => {
      try {
        setLogs((await api('/api/logs?tail=500')).lines);
        setLogError(null);
      } catch (e) {
        setLogError(e.message);
      }
    },
    2000,
    page === 'logs' || status === 'starting',
  );

  async function send(action, profile) {
    setPending(action);
    try {
      await api('/api/engine', { method: 'POST', body: { action, profile } });
      if (action === 'start') markSetupDone();
      await refresh();
    } catch (e) {
      notify(e.message);
    }
    setPending(null);
  }

  // Anything that would cut off a serving engine asks first.
  function act(action, name) {
    const { engine, health, profiles } = data;
    const target = action === 'start' ? (name ?? engine.profile ?? profiles[0]?.name) : undefined;
    const switching = target !== undefined && target !== engine.profile;
    const serving = engine.status === 'running' || (switching && engine.status === 'starting');
    const run = () => send(action, target);
    if (!serving) return run();

    const find = (n) => profiles.find((p) => p.name === n);
    const model = liveModel || find(engine.profile)?.model_id || engine.profile;
    const next = find(switching ? target : engine.profile);
    const nextBytes = profileBytes(next);
    const size = nextBytes ? ` (${gib(nextBytes)})` : '';
    const busy = health?.busy_slots ?? 0;
    const cut = busy ? ` ${busy} ${busy === 1 ? 'request' : 'requests'} in progress will be cut off.` : '';

    const questions = {
      stop: {
        title: 'Stop the engine?',
        body: `${model} stops serving.${cut}`,
        confirm: 'Stop engine',
        danger: true,
      },
      restart: {
        title: 'Restart the engine?',
        body: `${model} is unavailable while its weights${size} reload.${cut}`,
        confirm: 'Restart',
      },
      start: {
        title: `Switch to ${target}?`,
        body: `${model} stops and ${next?.model_id || target}${size} loads.${cut}`,
        confirm: 'Switch',
      },
    };
    setQuestion({ ...questions[action], onConfirm: run });
  }

  const liveModel = !offline && status === 'running' && data.health?.status === 'ok' &&
    typeof data.health.model === 'string' && data.health.model.trim() ? data.health.model : '';
  const lastLine = logs?.findLast((line) => line.trim());

  return (
    <LafProvider status={status} offline={Boolean(offline)} telemetry={lafTelemetry}>
      <Box sx={{ display: 'flex', flexDirection: { xs: 'column', sm: 'row' }, minHeight: '100dvh', pl: 'env(safe-area-inset-left)', pr: 'env(safe-area-inset-right)' }}>
        <Box
          component="header"
          sx={{
            display: { xs: 'none', sm: 'flex' },
            flexDirection: 'column',
            alignItems: 'center',
            flexShrink: 0,
            width: 96,
            height: '100dvh',
            position: 'sticky',
            top: 0,
            overflowY: 'auto',
            bgcolor: 'md.surfaceContainerLow',
            borderRight: '1px solid',
            borderColor: 'md.outlineVariant',
            '& > *': { flexShrink: 0 },
            pt: 'max(16px, env(safe-area-inset-top))',
            pb: 'max(16px, env(safe-area-inset-bottom))',
            px: 1,
            '@media (max-height: 480px)': {
              pt: 'max(4px, env(safe-area-inset-top))',
              pb: 'max(4px, env(safe-area-inset-bottom))',
              '& nav': { mt: 0, gap: 0 },
              '& nav a': { py: 0.25 },
            },
          }}
        >
          <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'center', '@media (max-height: 480px)': { display: 'none' } }}>
            <LafMark size={48} variant="monolith" onClick={() => go('models')} />
            <BrandWordmark />
          </Box>
          <Box component="nav" aria-label="Main" sx={{ display: 'flex', flexDirection: 'column', gap: 0.5, width: '100%', mt: 2.5, mb: 'auto' }}>
            <Destinations page={page} downloads={downloads} />
          </Box>
          {updateInfo?.current_version && (
            <Box
              component="span"
              sx={(theme) => ({
                mb: '12px',
                maxWidth: '100%',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
                fontFamily: mono,
                fontSize: '11px',
                lineHeight: 1,
                fontVariantNumeric: 'tabular-nums',
                color: theme.vars.palette.md.onSurfaceVariant,
                userSelect: 'none',
                ...theme.applyStyles('dark', { color: '#6e6e7c' }),
              })}
            >
              {updateInfo.current_version}
            </Box>
          )}
          <Tooltip title="Repeat setup" placement="right">
            <IconButton aria-label="Repeat setup" onClick={() => openSetup(0)} sx={{ color: 'md.onSurfaceVariant', mb: 0.5 }}>
              <RestartAltRounded />
            </IconButton>
          </Tooltip>
          <ThemeToggle placement="right" />
        </Box>

        <Box
          component="header"
          sx={{
            display: { xs: 'flex', sm: 'none' },
            alignItems: 'center',
            gap: 1.5,
            px: 2,
            height: 64,
            bgcolor: 'md.surfaceContainerLow',
            borderBottom: '1px solid',
            borderColor: 'md.outlineVariant',
            mt: 'env(safe-area-inset-top)',
            '@media (max-height: 440px)': { height: 48 },
          }}
        >
          <LafMark size={36} variant="monolith" onClick={() => go('models')} />
          <Typography variant="h5" component="span" sx={{ mr: 'auto', fontWeight: 700, letterSpacing: '-0.01em' }}>
            faf
          </Typography>
          <Tooltip title="Repeat setup">
            <IconButton aria-label="Repeat setup" onClick={() => openSetup(0)} sx={{ color: 'md.onSurfaceVariant' }}>
              <RestartAltRounded />
            </IconButton>
          </Tooltip>
          <ThemeToggle />
        </Box>

        {/* Columns all the way down, so Logs and the raw editor can fill the height that is left. */}
        <Box component="main" sx={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', px: { xs: 1.5, sm: 3 }, pt: { xs: 2, sm: 2.5 }, pb: { xs: 'calc(88px + env(safe-area-inset-bottom))', sm: 3 } }}>
          <Box
            onInput={toast.open && toast.local ? dismiss : undefined}
            sx={{ flex: 1, width: '100%', maxWidth: 1200, mx: 'auto', display: 'flex', flexDirection: 'column', gap: { xs: 2, sm: 2.5 } }}
          >
            {offline && data && <Alert severity="error">{offline} Retrying…</Alert>}
            {!offline && configError && (
              <Alert severity="error" action={<Button color="inherit" size="small" onClick={loadWebuiConfig}>Retry</Button>}>
                {configError}
              </Alert>
            )}

            {offline && !data ? (
              <Empty icon={CloudOffRounded} mascot title={`${offline} Retrying…`} />
            ) : (
              <>
                {data?.engine?.profile && (
                  <Typography
                    variant="caption"
                    component="div"
                    sx={{
                      px: 0.5,
                      mb: -1,
                      color: 'md.onSurfaceVariant',
                      fontWeight: 600,
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      gap: 0.75,
                    }}
                  >
                    <span>
                      {!offline && (status === 'running' || status === 'starting') ? 'Running:' : 'Active profile:'}
                    </span>
                    <Box component="span" sx={{ fontFamily: mono, color: 'md.onSurface', overflowWrap: 'anywhere' }}>
                      {data.engine.profile}
                    </Box>
                  </Typography>
                )}
                <EngineSummary
                  engine={data?.engine}
                  liveModel={liveModel}
                  profiles={data?.profiles ?? []}
                  selectedProfile={data?.profiles?.some((p) => p.name === selected) ? selected : undefined}
                  offline={Boolean(offline)}
                  pending={pending}
                  lastLine={lastLine}
                  compact={page !== 'models'}
                  page={page}
                  onAction={act}
                  onLogs={() => go('logs')}
                  downloadFor={downloads.forProfile}
                  suggestedProfile={downloads.suggested}
                />
                {page === 'models' && !pending && liveModel && (
                  <ClientHelp key={liveModel} model={liveModel} localURL={data.engine.local_api_url} />
                )}
                {page === 'models' && (
                  <Models
                    data={data}
                    downloads={downloads}
                    scanDirs={webuiConfig?.scan_dirs}
                    offline={Boolean(offline)}
                    pending={pending}
                    ask={setQuestion}
                    notify={notify}
                    refresh={refresh}
                    onAction={act}
                    onProfileCreated={markSetupDone}
                    onEdit={(name) => {
                      setSelected(name);
                      go('settings');
                    }}
                  />
                )}
                <Settings
                  active={page === 'settings'}
                  data={data}
                  offline={Boolean(offline)}
                  selected={selected}
                  onSelect={setSelected}
                  ask={setQuestion}
                  notify={notifySettings}
                  refresh={refresh}
                  onAction={act}
                  scanDirsCount={webuiConfig?.scan_dirs?.length ?? 0}
                  pathsVersion={pathsVersion}
                  onOpenSetup={openSetup}
                />
                <Status
                  active={page === 'status'}
                  data={data}
                  offline={Boolean(offline)}
                  metrics={metrics}
                  metricsError={metricsError}
                />
                {page === 'logs' && <Logs lines={logs} error={logError} offline={Boolean(offline)} engineStatus={status} />}
              </>
            )}
          </Box>
        </Box>

        <Box
          component="nav"
          aria-label="Main"
          sx={{
            display: { xs: 'flex', sm: 'none' },
            position: 'fixed',
            bottom: 0,
            insetInline: 0,
            zIndex: 'appBar',
            bgcolor: 'md.surfaceContainerLow',
            borderTop: '1px solid',
            borderColor: 'md.outlineVariant',
            px: 1,
            pt: 0.5,
            pb: 'calc(4px + env(safe-area-inset-bottom))',
          }}
        >
          <Destinations page={page} downloads={downloads} />
        </Box>

        <ConfirmDialog request={question} onClose={() => setQuestion(null)} />
        <UpdateChip disabled={offline || !data} onInfo={setUpdateInfo} />
        <SetupWizard
          open={setupState.open}
          initialStep={setupState.step}
          config={webuiConfig}
          configError={configError}
          onRetryConfig={loadWebuiConfig}
          downloadRoot={downloads.catalog?.root}
          paths={wizardPaths}
          profiles={data?.profiles ?? []}
          engine={data?.engine}
          onClose={() => setSetupState((s) => ({ ...s, open: false }))}
          onChooseModel={() => downloads.show(undefined, true)}
          onSaved={handleConfigSaved}
          notify={notify}
        />
        <Snackbar
          key={toast.message}
          open={toast.open}
          message={toast.message}
          autoHideDuration={6000}
          onClose={(_, reason) => (toast.local || reason !== 'clickaway') && dismiss()}
          action={
            <IconButton size="small" aria-label="Dismiss notification" onClick={dismiss}>
              <CloseRounded fontSize="small" />
            </IconButton>
          }
          sx={{
            zIndex: (theme) => theme.zIndex.modal - 1,
            bottom: { xs: 'calc(88px + env(safe-area-inset-bottom))', sm: 24 },
            ...(page === 'settings' && !toast.local && { top: 'max(12px, env(safe-area-inset-top))', bottom: 'auto' }),
            left: { xs: 12, sm: 'calc(112px + env(safe-area-inset-left))' },
            right: { xs: 12, sm: 'max(24px, env(safe-area-inset-right))' },
            maxWidth: { sm: 480 },
          }}
        />
      </Box>
    </LafProvider>
  );
}

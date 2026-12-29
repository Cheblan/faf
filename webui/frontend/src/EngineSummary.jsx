import ArticleRounded from '@mui/icons-material/ArticleRounded';
import PlayCircleRounded from '@mui/icons-material/PlayCircleRounded';
import CloudOffRounded from '@mui/icons-material/CloudOffRounded';
import DownloadRounded from '@mui/icons-material/DownloadRounded';
import ErrorRounded from '@mui/icons-material/ErrorRounded';
import HourglassTopRounded from '@mui/icons-material/HourglassTopRounded';
import LinkOffRounded from '@mui/icons-material/LinkOffRounded';
import PlayArrowRounded from '@mui/icons-material/PlayArrowRounded';
import RestartAltRounded from '@mui/icons-material/RestartAltRounded';
import SearchOffRounded from '@mui/icons-material/SearchOffRounded';
import StopCircleRounded from '@mui/icons-material/StopCircleRounded';
import StopRounded from '@mui/icons-material/StopRounded';
import UpdateRounded from '@mui/icons-material/UpdateRounded';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Skeleton from '@mui/material/Skeleton';
import Typography from '@mui/material/Typography';
import LafMark, { useLafInfo } from './LafMark.jsx';
import { cardSurface, mono } from './theme.jsx';
import { WavyProgress } from './ui.jsx';
import { duration, profileProblem } from './util.js';

// Every state has its own icon, word, and monolith token — color is never the only signal.
const STATES = {
  running: ['Running', PlayCircleRounded, 'monolithHero', 'monolithHeroInk', 'hero'],
  starting: ['Starting', HourglassTopRounded, 'primaryContainer', 'onPrimaryContainer', 'hero'],
  stopping: ['Stopping', HourglassTopRounded, 'primaryContainer', 'onPrimaryContainer', 'hero'],
  stopped: ['Stopped', StopCircleRounded, 'monolithStopped', 'monolithStoppedInk', 'neutral'],
  failed: ['Failed', ErrorRounded, 'monolithFailed', 'monolithFailedInk', 'hero'],
  missing: ['No engine container', SearchOffRounded, 'monolithFailed', 'monolithFailedInk', 'hero'],
  unavailable: ['Podman unavailable', LinkOffRounded, 'monolithFailed', 'monolithFailedInk', 'hero'],
  offline: ['Disconnected', CloudOffRounded, 'monolithStopped', 'monolithStoppedInk', 'neutral'],
};

const RUNTIME_LABEL = {
  podman: 'Podman',
  docker: 'Docker',
  supervisor: 'Supervisor',
  systemd: 'systemd',
  'systemd-user': 'systemd',
};

const GUIDANCE = {
  missing: 'webui/up.sh',
  unavailable: 'systemctl --user enable --now podman.socket && webui/up.sh',
};

function MetaPill({ icon: Icon, iconColor = 'md.tertiary', children, sx }) {
  return (
    <Box
      component="span"
      sx={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: 0.75,
        height: 28,
        px: 1.25,
        borderRadius: '10px',
        bgcolor: 'md.surfaceContainerHigh',
        color: 'md.onSurface',
        border: '1px solid',
        borderColor: 'md.outlineVariant',
        typography: 'caption',
        fontWeight: 500,
        fontVariantNumeric: 'tabular-nums',
        whiteSpace: 'nowrap',
        ...sx,
      }}
    >
      {Icon && <Icon sx={{ fontSize: 16, color: iconColor }} />}
      {children}
    </Box>
  );
}

export default function EngineSummary(props) {
  const { engine, profiles, selectedProfile, offline, pending, lastLine, compact, page, onAction, onLogs } = props;
  const laf = useLafInfo();
  if (!engine) return <Skeleton variant="rounded" height={compact ? 72 : 192} sx={{ borderRadius: compact ? '18px' : '24px' }} />;

  const status = offline ? 'offline' : engine.status;
  const rtLabel = RUNTIME_LABEL[engine.runtime] ?? 'Podman';
  const isSystemd = engine.runtime === 'systemd' || engine.runtime === 'systemd-user';
  const stateEntry =
    status === 'missing'
      ? [isSystemd ? 'No engine service' : 'No engine container', SearchOffRounded, 'monolithFailed', 'monolithFailedInk', 'hero']
      : status === 'unavailable'
        ? [`${rtLabel} unavailable`, LinkOffRounded, 'monolithFailed', 'monolithFailedInk', 'hero']
        : (STATES[status] ?? STATES.stopped);
  const [label, Icon, monoBg, monoInk, panelRole] = stateEntry;
  const targetName = status === 'stopped'
    ? (page === 'settings' && selectedProfile ? selectedProfile : props.suggestedProfile)
    : undefined;
  const shownName = targetName ?? engine.profile;
  const profile = profiles.find((p) => p.name === shownName);
  const loading = status === 'starting' || status === 'stopping';
  const containerUp = status === 'running' || status === 'starting' || (status === 'failed' && engine.exit_code == null);
  const guidance = engine.guidance || GUIDANCE[status];
  const size = compact ? 'small' : 'medium';

  const elapsed = engine.since && containerUp && status !== 'failed' ? duration(Date.now() / 1000 - engine.since) : null;
  const timing = elapsed && (status === 'running' ? `Up ${elapsed}` : `Process up ${elapsed}`);
  const liveRate = status === 'running' && laf?.liveRate > 0.1 ? laf.liveRate : 0;

  const headline = props.liveModel || profile?.model_id || shownName || 'No model selected';
  const facts = [
    shownName && shownName !== headline && `Profile ${shownName}`,
    profile && !engine.stale && `port ${profile.port}`,
  ].filter(Boolean);
  const target = shownName ? profile : profiles[0];
  const problem = profileProblem(target, engine);
  const download = problem && !containerUp && props.downloadFor(target);

  const button = (action, text, ButtonIcon, variant) => (
    <Button
      key={action}
      size={size}
      variant={variant}
      startIcon={<ButtonIcon />}
      loading={pending === action}
      loadingPosition="start"
      disabled={
        offline ||
        status === 'stopping' ||
        (Boolean(pending) && pending !== action) ||
        !profiles.length ||
        (action !== 'stop' && Boolean(problem))
      }
      onClick={() => onAction(action, action === 'start' ? targetName : undefined)}
    >
      {text}
    </Button>
  );

  const actions = [];
  if ((status === 'failed' || status === 'starting') && page !== 'logs') {
    actions.push(
      <Button key="logs" size={size} variant="outlined" startIcon={<ArticleRounded />} onClick={onLogs}>
        View logs
      </Button>,
    );
  }
  if (!guidance && !offline) {
    if (containerUp || status === 'stopping') {
      actions.push(button('stop', 'Stop', StopRounded, 'outlined'));
      if (status !== 'starting' && status !== 'stopping') {
        actions.push(button('restart', 'Restart', RestartAltRounded, 'contained'));
      }
    } else if (download) {
      actions.push(
        <Button key="download" size={size} variant="contained" startIcon={<DownloadRounded />} onClick={download.open}>
          {download.label}
        </Button>,
      );
    } else {
      actions.push(button('start', 'Start', PlayArrowRounded, 'contained'));
    }
  }

  const stale = engine.stale && !offline && (
    <MetaPill icon={UpdateRounded} iconColor="md.onWarningContainer" sx={{ bgcolor: 'md.warningContainer', color: 'md.onWarningContainer', borderColor: 'transparent' }}>
      Restart to apply
    </MetaPill>
  );

  if (compact) {
    return (
      <Box
        component="section"
        aria-label="Engine"
        sx={[
          cardSurface(status === 'running' || status === 'starting' || status === 'stopping' ? 'hero' : 'neutral'),
          {
            borderRadius: '18px',
            px: { xs: 1.5, sm: 2 },
            py: { xs: 1.25, sm: 1.5 },
            overflowWrap: 'anywhere',
          },
        ]}
      >
        <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1.25 }}>
          <Box
            role="status"
            sx={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 0.75,
              height: 30,
              px: 1.25,
              borderRadius: '10px',
              bgcolor: `md.${monoBg}`,
              color: `md.${monoInk}`,
              typography: 'button',
              fontSize: '0.8125rem',
              fontWeight: 600,
              whiteSpace: 'nowrap',
            }}
          >
            <Icon sx={{ fontSize: 17, ...(status === 'stopping' && { transform: 'rotate(180deg)' }) }} />
            {label}
          </Box>
          <Typography variant="h6" component="h1" sx={{ flex: '1 1 10rem', minWidth: 0, overflowWrap: 'anywhere' }}>
            {headline}
          </Typography>
          {timing && (
            <Typography variant="caption" sx={{ color: 'md.onSurfaceVariant', fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }}>
              {timing}
            </Typography>
          )}
          {liveRate > 0 && (
            <MetaPill sx={{ bgcolor: 'md.decodeAmbient', color: 'md.onSurface', borderColor: 'transparent' }}>
              {liveRate.toFixed(1)} tok/s
            </MetaPill>
          )}
          {stale}
          {actions.length > 0 && (
            <Box sx={{ display: 'flex', gap: 0.75, flexWrap: 'wrap', ml: { sm: 'auto' } }}>
              {actions}
            </Box>
          )}
        </Box>
        {loading && (
          <Box sx={{ mt: 1.25 }}>
            <WavyProgress label={`Engine is ${status}`} color="md.primary" />
          </Box>
        )}
        {(status === 'failed' || guidance) && (
          <Box role="alert" sx={{ mt: 1 }}>
            <Typography variant="caption" color="md.error" sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
              {engine.detail || (engine.exit_code != null ? `The engine exited with code ${engine.exit_code}.` : 'The engine stopped unexpectedly.')}
            </Typography>
          </Box>
        )}
      </Box>
    );
  }

  // Canonical dual-card split hero matching docs/faf-hero.svg (borderless monolith + 10px gap + ambient panel).
  return (
    <Box
      component="section"
      aria-label="Engine"
      sx={{
        display: 'grid',
        gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'minmax(176px, 232px) minmax(0, 1fr)' },
        gap: '10px',
        alignItems: 'stretch',
      }}
    >
      {/* Left monolith */}
      <Box
        role="status"
        sx={(theme) => ({
          display: 'flex',
          flexDirection: { xs: 'row', sm: 'column' },
          alignItems: { xs: 'center', sm: 'flex-start' },
          justifyContent: { xs: 'space-between', sm: 'space-between' },
          gap: 1.5,
          px: { xs: 2.25, sm: 3 },
          py: { xs: 2, sm: 2.75 },
          borderRadius: { xs: '20px', sm: '24px' },
          bgcolor: theme.vars.palette.md[monoBg],
          color: theme.vars.palette.md[monoInk],
          ...((status === 'stopped' || status === 'offline') && {
            border: '1px solid',
            borderColor: 'md.outlineVariant',
          }),
          ...((status === 'starting' || status === 'stopping') && {
            border: '1px solid',
            borderColor: `color-mix(in srgb, ${theme.vars.palette.md.primary} 30%, transparent)`,
          }),
          minHeight: { xs: 'auto', sm: 192 },
          WebkitFontSmoothing: 'antialiased',
          MozOsxFontSmoothing: 'grayscale',
          willChange: 'transform',
          transform: 'translateZ(0)',
        })}
      >
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <Icon sx={{ fontSize: { xs: 22, sm: 24 }, flexShrink: 0, ...(status === 'stopping' && { transform: 'rotate(180deg)' }) }} />
          <Typography
            component="span"
            sx={{
              fontWeight: 600,
              fontSize: { xs: '1.125rem', sm: '1.375rem' },
              lineHeight: 1.2,
              letterSpacing: '-0.01em',
            }}
          >
            {label}
          </Typography>
        </Box>
        <Box sx={{ textAlign: { xs: 'right', sm: 'left' } }}>
          {timing && (
            <Typography
              component="div"
              sx={{
                fontSize: '0.8125rem',
                fontWeight: 500,
                opacity: 0.94,
                fontVariantNumeric: 'tabular-nums',
              }}
            >
              {timing}
            </Typography>
          )}
          <Typography
            component="div"
            sx={{
              fontSize: '0.75rem',
              fontWeight: 600,
              opacity: 0.86,
              textTransform: 'uppercase',
              letterSpacing: '0.07em',
              mt: { xs: 0, sm: 0.25 },
            }}
          >
            {rtLabel}
          </Typography>
        </Box>
      </Box>

      {/* Right ambient panel */}
      <Box
        sx={[
          cardSurface(panelRole),
          {
            display: 'grid',
            gridTemplateColumns: { xs: 'minmax(0, 1fr)', md: 'minmax(0, 1fr) auto' },
            alignItems: 'center',
            columnGap: 3,
            minHeight: { xs: 'auto', sm: 192 },
            px: { xs: 2.25, sm: 3.25 },
            py: { xs: 2.25, sm: 2.5 },
            borderRadius: { xs: '20px', sm: '24px' },
            minWidth: 0,
            overflowWrap: 'anywhere',
          },
        ]}
      >
        <Box sx={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between', gap: 2, minWidth: 0, alignSelf: 'stretch' }}>
          <Box sx={{ minWidth: 0 }}>
            <Typography
              variant="h1"
              component="h1"
              sx={{
                fontSize: { xs: '1.625rem', sm: '2.125rem' },
                lineHeight: 1.15,
                letterSpacing: '-0.02em',
                color: 'md.onSurface',
                overflowWrap: 'anywhere',
              }}
            >
              {headline}
            </Typography>
            <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1, mt: 1.25 }}>
              {facts.map((fact) => (
                <MetaPill key={fact}>{fact}</MetaPill>
              ))}
              {liveRate > 0 && (
                <MetaPill
                  sx={{
                    bgcolor: 'md.surfaceContainerHigh',
                    color: 'md.onSurface',
                    borderColor: 'md.secondary',
                  }}
                >
                  Decode {liveRate.toFixed(1)} tok/s
                </MetaPill>
              )}
              {stale}
            </Box>
          </Box>

          {problem && !guidance && !offline && !loading && (
            <Typography variant="body2" sx={{ color: download?.hint ? 'md.onSurface' : 'md.error', fontWeight: 600 }}>
              {download?.hint || download?.warning || problem}
            </Typography>
          )}

          {loading && (
            <Box>
              <WavyProgress label={`Engine is ${status}`} color="md.primary" />
              {lastLine && (
                <Typography noWrap variant="caption" component="p" title={lastLine} sx={{ fontFamily: mono, mt: 1, color: 'md.onSurfaceVariant' }}>
                  {lastLine.replace(/^\d{4}-\d\d-\d\d [\d:.]+ [A-Z]{3} /, '')}
                </Typography>
              )}
            </Box>
          )}

          {(status === 'failed' || guidance) && (
            <Box role="alert" sx={{ p: 1.5, borderRadius: '14px', bgcolor: 'md.errorContainer', color: 'md.onErrorContainer' }}>
              <Typography variant="body2" sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', maxHeight: 120, overflow: 'auto' }}>
                {engine.detail || (engine.exit_code != null ? `The engine exited with code ${engine.exit_code}.` : 'The engine stopped unexpectedly.')}
              </Typography>
              {guidance && (
                <Box
                  component="code"
                  aria-label="Command to run on the box"
                  sx={{
                    display: 'inline-block',
                    mt: 1,
                    px: 1.5,
                    py: 0.75,
                    borderRadius: '8px',
                    bgcolor: 'md.surfaceContainerLowest',
                    color: 'md.onSurface',
                    fontFamily: mono,
                    fontSize: '0.75rem',
                    userSelect: 'all',
                    overflowWrap: 'anywhere',
                  }}
                >
                  {guidance}
                </Box>
              )}
            </Box>
          )}

          {actions.length > 0 && (
            <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1, pt: 0.5 }}>
              {actions}
            </Box>
          )}
        </Box>

        <Box
          title={
            liveRate > 0
              ? `Laf · 10 tokens = 1 full spin · ${liveRate.toFixed(1)} tok/s`
              : 'Laf · 10 tokens = 1 full spin'
          }
          sx={{
            display: { xs: 'none', md: 'flex' },
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 0.5,
            pr: 0.5,
            flexShrink: 0,
            opacity: status === 'stopped' || status === 'offline' ? 0.55 : 1,
            transition: 'opacity 180ms',
          }}
        >
          <LafMark size={78} variant="bare" />
          <Typography
            variant="caption"
            component="span"
            sx={{
              fontSize: '0.6875rem',
              fontWeight: 500,
              letterSpacing: 0,
              lineHeight: 1.2,
              color: 'md.onSurfaceVariant',
              opacity: 0.82,
              whiteSpace: 'nowrap',
              userSelect: 'none',
            }}
          >
            he&apos;s called Laf btw
          </Typography>
        </Box>
      </Box>
    </Box>
  );
}

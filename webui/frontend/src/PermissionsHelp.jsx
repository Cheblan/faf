import ExpandMoreRounded from '@mui/icons-material/ExpandMoreRounded';
import LockOutlined from '@mui/icons-material/LockOutlined';
import MemoryRounded from '@mui/icons-material/MemoryRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Chip from '@mui/material/Chip';
import Collapse from '@mui/material/Collapse';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import Typography from '@mui/material/Typography';
import { useState } from 'react';
import { CopyBlock } from './ui.jsx';

const parentDir = (p) => {
  if (!p) return '';
  const clean = p.replace(/\/+$/, '');
  const idx = clean.lastIndexOf('/');
  return idx > 0 ? clean.slice(0, idx) : '/';
};

const homeRoot = (p) => {
  if (!p) return '';
  const m = p.match(/^(\/home\/[^/]+|\/root)(?:\/|$)/);
  return m ? m[1] : '';
};

const modeLabel = (mode) => {
  if (mode === 'systemd') return 'systemd';
  if (mode === 'container') return 'Podman / container';
  return 'bare host';
};

export function buildPermissionSnippets({ deployMode, engineUser, webuiUser, hasAllowHelper, weightsPath, cacheDir, promptCache, issues }) {
  const mode = deployMode || 'bare';
  const eUser = engineUser || (mode === 'systemd' ? 'faf' : 'user');
  const wUser = webuiUser || (mode === 'systemd' ? 'faf-webui' : eUser);
  const weightsDir = parentDir(weightsPath) || '/models';
  const effectiveCacheDir = cacheDir || `${parentDir(weightsDir) || '/models'}/prompt-cache`;
  const cacheOn = promptCache === 'on' || promptCache === 'disk' || promptCache === undefined || promptCache === null;
  const needsProtectHome = issues.some((i) => i.status === 'protect_home');
  const homePath = homeRoot(weightsPath) || homeRoot(effectiveCacheDir) || '/home/<user>';
  const primary = [];
  const manual = [];

  if (mode === 'systemd') {
    if (hasAllowHelper) {
      const cacheFlag = cacheOn ? ` --cache-dir "${effectiveCacheDir}"` : ' --no-cache';
      primary.push({
        label: 'Recommended one-liner (ACLs + /home drop-ins)',
        code: `sudo faf-allow "${weightsDir}"${cacheFlag}`,
      });
    }
    const targetManual = hasAllowHelper ? manual : primary;
    targetManual.push({
      label: 'Read access to model weights (chmod or ACL)',
      code: `sudo chmod -R a+rX "${weightsDir}"\n# or without changing owner:\nsudo setfacl -R -m u:${eUser}:rX,u:${wUser}:rX "${weightsDir}"`,
    });
    if (cacheOn) {
      targetManual.push({
        label: 'Write access for disk prompt-cache (or switch to RAM cache)',
        code: `sudo mkdir -p "${effectiveCacheDir}" && sudo chown ${eUser}:${eUser} "${effectiveCacheDir}"`,
      });
    }
    if (needsProtectHome || homeRoot(weightsPath) || homeRoot(effectiveCacheDir)) {
      targetManual.push({
        label: 'Allow models under /home in both systemd services',
        code: `sudo systemctl edit faf-server.service faf-webui.service\n# add:\n[Service]\nProtectHome=read-only\n\nsudo setfacl -m u:${eUser}:x,u:${wUser}:x "${homePath}"\nsudo systemctl daemon-reload && sudo systemctl restart faf-server.service faf-webui.service`,
      });
    }
  } else if (mode === 'container') {
    const lines = [`- ${weightsDir}:${weightsDir}:ro,Z`];
    if (cacheOn) {
      lines.push(`- ${effectiveCacheDir}:${effectiveCacheDir}:rw,Z`);
    }
    primary.push({
      label: 'Bind mounts for compose.yaml / podman run',
      code: lines.join('\n'),
      note: 'Use :Z for SELinux (Fedora/RHEL) and ensure host cache dir is writable by the container UID (--userns=keep-id or chmod/chown).',
    });
  } else {
    primary.push({
      label: `Grant access to ${eUser}`,
      code: `chmod -R u+rX "${weightsDir}"${cacheOn ? `\nmkdir -p "${effectiveCacheDir}" && chown ${eUser} "${effectiveCacheDir}"` : ''}`,
    });
  }
  return { primary, manual };
}

export function shouldAutoShowBanner(issues, deployMode) {
  if (!issues || !issues.length) return false;
  return issues.some((i) => i.status === 'permission_denied' || i.status === 'protect_home' || (deployMode === 'container' && i.status === 'not_found'));
}

export function canOfferRamCache(issues, promptCache) {
  if (!issues || !issues.length) return false;
  const cacheIssue = issues.some(
    (i) => i.key === 'prompt-cache-dir' && (i.status === 'permission_denied' || i.status === 'protect_home' || i.status === 'not_found'),
  );
  const diskEnabled = promptCache === 'on' || promptCache === 'disk' || promptCache === undefined || promptCache === null;
  return cacheIssue && diskEnabled;
}

export function PermissionsAlert({ env, weightsPath, cacheDir, promptCache, issues, onOpenHelp, onSwitchRamCache, switchingRam, unsaved }) {
  const [showManual, setShowManual] = useState(false);
  const mode = env?.deploy_mode || 'bare';
  if (!shouldAutoShowBanner(issues, mode)) return null;
  const { primary, manual } = buildPermissionSnippets({
    deployMode: mode,
    engineUser: env?.engine_user,
    webuiUser: env?.webui_user,
    hasAllowHelper: env?.has_allow_helper,
    weightsPath,
    cacheDir,
    promptCache,
    issues,
  });
  const offerRam = Boolean(onSwitchRamCache) && canOfferRamCache(issues, promptCache);
  const summary = issues
    .filter((i) => i.status === 'permission_denied' || i.status === 'protect_home' || (mode === 'container' && i.status === 'not_found'))
    .map((i) => `${i.key} (${i.status})`)
    .join(', ');
  return (
    <Alert
      severity="warning"
      icon={false}
      sx={{
        mb: 1.5,
        borderRadius: '14px',
        '& .MuiAlert-message': { width: '100%' },
      }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <LockOutlined fontSize="small" />
        <Typography variant="subtitle2">Path access issue ({modeLabel(mode)})</Typography>
        <Button size="small" color="inherit" onClick={onOpenHelp} sx={{ ml: 'auto', px: 1, minHeight: 44, flexShrink: 0 }}>
          All tips
        </Button>
      </Box>
      {summary}
      {offerRam && (
        <Box sx={{ my: 0.75 }}>
          <Button
            size="small"
            variant="contained"
            color="warning"
            startIcon={<MemoryRounded fontSize="small" />}
            disabled={switchingRam || unsaved}
            onClick={onSwitchRamCache}
            sx={{ textTransform: 'none', borderRadius: '8px', minHeight: 44 }}
          >
            {switchingRam ? 'Switching…' : 'Use RAM prompt cache'}
          </Button>
          {unsaved && (
            <Typography variant="body2" sx={{ mt: 0.5 }}>
              Save or discard your edits before switching to RAM.
            </Typography>
          )}
        </Box>
      )}
      {primary.slice(0, 2).map((b, idx) => (
        <Box key={idx}>
          <CopyBlock code={b.code} label={b.label} />
          {b.note && (
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: -0.75, mb: 0.75 }}>
              {b.note}
            </Typography>
          )}
        </Box>
      ))}
      {manual.length > 0 && (
        <Box sx={{ mt: 0.5 }}>
          <Button
            size="small"
            color="inherit"
            endIcon={<ExpandMoreRounded sx={{ transform: showManual ? 'rotate(180deg)' : 'none', transition: 'transform 0.15s' }} />}
            onClick={() => setShowManual((v) => !v)}
            aria-expanded={showManual}
            sx={{ textTransform: 'none', px: 0.5, minHeight: 44 }}
          >
            Manual commands
          </Button>
          <Collapse in={showManual}>
            {manual.map((b, idx) => (
              <Box key={idx}>
                <CopyBlock code={b.code} label={b.label} />
              </Box>
            ))}
          </Collapse>
        </Box>
      )}
    </Alert>
  );
}

export function PermissionsDialog({ open, onClose, env, weightsPath, cacheDir, promptCache, issues }) {
  const [showManual, setShowManual] = useState(false);
  const mode = env?.deploy_mode || 'bare';
  const { primary, manual } = buildPermissionSnippets({
    deployMode: mode,
    engineUser: env?.engine_user,
    webuiUser: env?.webui_user,
    hasAllowHelper: env?.has_allow_helper,
    weightsPath,
    cacheDir,
    promptCache,
    issues: issues || [],
  });
  return (
    <Dialog open={open} onClose={onClose} maxWidth="sm" fullWidth slotProps={{ paper: { sx: { m: { xs: 1.5, sm: 3 }, width: '100%' } } }}>
      <DialogTitle sx={{ display: 'flex', alignItems: 'center', gap: 1, px: { xs: 2, sm: 3 }, typography: { xs: 'h6', sm: 'h4' } }}>
        <LockOutlined fontSize="small" />
        Permissions & mounts
        <Chip size="small" label={modeLabel(mode)} sx={{ ml: 'auto', display: { xs: 'none', sm: 'inline-flex' } }} />
      </DialogTitle>
      <DialogContent dividers sx={{ py: 1.5, px: { xs: 2, sm: 3 } }}>
        <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
          Detected runtime: <b>{modeLabel(mode)}</b>
          {env?.engine_user ? ` (engine user: ${env.engine_user}` : ''}
          {env?.webui_user && env?.engine_user && mode === 'systemd' ? `, webui: ${env.webui_user})` : env?.engine_user ? ')' : ''}.
          Commands below use the paths from the selected profile.
        </Typography>
        {primary.map((b, idx) => (
          <Box key={idx}>
            <CopyBlock code={b.code} label={b.label} />
            {b.note && (
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: -0.75, mb: 1 }}>
                {b.note}
              </Typography>
            )}
          </Box>
        ))}
        {manual.length > 0 && (
          <Box sx={{ mt: 0.5 }}>
            <Button
              size="small"
              color="inherit"
              endIcon={<ExpandMoreRounded sx={{ transform: showManual ? 'rotate(180deg)' : 'none', transition: 'transform 0.15s' }} />}
              onClick={() => setShowManual((v) => !v)}
              aria-expanded={showManual}
              sx={{ textTransform: 'none', px: 0.5, minHeight: 44 }}
            >
              Manual commands
            </Button>
            <Collapse in={showManual}>
              {manual.map((b, idx) => (
                <Box key={idx}>
                  <CopyBlock code={b.code} label={b.label} />
                </Box>
              ))}
            </Collapse>
          </Box>
        )}
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Close</Button>
      </DialogActions>
    </Dialog>
  );
}

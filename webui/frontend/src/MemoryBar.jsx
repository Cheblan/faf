import Box from '@mui/material/Box';
import Chip from '@mui/material/Chip';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useState } from 'react';
import { cardSurface, mix, mono } from './theme.jsx';
import { api, count, usePoll } from './util.js';

const GIB = 2 ** 30;
const MIB = 2 ** 20;

const fmtBytes = (bytes) => {
  if (bytes == null || !Number.isFinite(bytes)) return '—';
  const abs = Math.abs(bytes);
  const sign = bytes < 0 ? '-' : '';
  if (abs >= GIB) return `${sign}${(abs / GIB).toFixed(1)}\u00a0GiB`;
  if (abs >= MIB) return `${sign}${Math.round(abs / MIB)}\u00a0MiB`;
  if (abs === 0) return '0\u00a0MiB';
  if (abs < 0.1 * MIB) return `${sign}<0.1\u00a0MiB`;
  return `${sign}${(abs / MIB).toFixed(1)}\u00a0MiB`;
};

const fmtSignedBytes = (bytes) => {
  if (!bytes || !Number.isFinite(bytes)) return '';
  return bytes > 0 ? `+${fmtBytes(bytes)}` : fmtBytes(bytes);
};

/** Poll GET /api/memory while enabled. */
export function useMemory(enabled = true, intervalMs = 2000) {
  const [memory, setMemory] = useState(null);
  const [error, setError] = useState(null);
  usePoll(
    async () => {
      try {
        const next = await api('/api/memory');
        setMemory(next);
        setError(null);
      } catch (e) {
        setError(e.message);
      }
    },
    intervalMs,
    enabled,
  );
  return { memory, error };
}

function effectivePoolTokens(slots, slotCap, totalCap) {
  const tc = Number(totalCap);
  if (Number.isFinite(tc) && tc > 0) return tc;
  const s = Number(slots);
  const sc = Number(slotCap);
  if (Number.isFinite(s) && s > 0 && Number.isFinite(sc) && sc > 0) return s * sc;
  return 0;
}

/**
 * Derive stacked bar segments + metadata from live /api/memory and optional
 * Settings preview overrides.
 */
function buildModel(memory, preview) {
  const total = memory?.host?.total_bytes ?? 0;
  if (total <= 0) return null;

  const liveEng = memory?.engine_running && memory?.engine ? memory.engine : null;
  const sysOther = memory?.system_other_bytes ?? Math.max(0, total - (memory?.host?.available_bytes ?? total));

  let mode = liveEng ? 'live' : 'host';
  let weights = 0;
  let kv = 0;
  let ngram = 0;
  let ngramDetail = '';
  let promptCache = 0;
  let promptCacheDetail = '';
  let rabitqMtp = 0;
  let lora = 0;
  let loraDetail = '';
  let vision = 0;
  let otherGpu = 0;
  let kvDetail = '';
  let margin = memory?.ram_margin_bytes ?? 0;
  let deltaNotes = [];
  let totalDelta = 0;

  if (preview) {
    const pEff = preview.eff ?? {};
    const profile = preview.profile;
    const isSameRunning = Boolean(liveEng && preview.isRunningProfile);

    if (pEff['prompt-cache-ram-margin-gib'] !== undefined && String(pEff['prompt-cache-ram-margin-gib']).trim() !== '') {
      const m = Number(pEff['prompt-cache-ram-margin-gib']);
      if (Number.isFinite(m) && m >= 0) margin = m * GIB;
    }

    if (isSameRunning) {
      mode = 'live';
      weights = liveEng.weights_bytes ?? 0;
      kv = liveEng.kv_bytes ?? 0;
      const ngramFull = liveEng.ngram_in_ram ? (liveEng.ngram_bytes ?? 0) : 0;
      const ngramRow = liveEng.ngram_row_cache_bytes ?? 0;
      ngram = ngramFull + ngramRow;
      ngramDetail = liveEng.ngram_in_ram ? 'Full n-gram table in RAM' : ngramRow > 0 ? 'LRU row cache in RAM' : '';
      promptCache = (liveEng.prompt_cache_ram_bytes ?? 0) + (liveEng.prompt_cache_spare_bytes ?? 0);
      rabitqMtp = liveEng.rabitq_mtp_bytes ?? 0;
      lora = (liveEng.lora_bytes ?? 0) + (liveEng.lora_scratch_bytes ?? 0);
      vision = liveEng.vision_bytes ?? 0;
      otherGpu = liveEng.other_gpu_bytes ?? 0;

      // Apply unsaved deltas for immediate visual feedback.
      const prevKvPrec = (liveEng.kv_cache || '').toLowerCase();
      const nextKvPrec = String(pEff['kv-cache'] ?? prevKvPrec).toLowerCase();
      let estKv = kv;
      if (kv > 0 && prevKvPrec && nextKvPrec && prevKvPrec !== nextKvPrec) {
        if (prevKvPrec === 'bf16' && nextKvPrec === 'q8') estKv *= 0.56;
        else if (prevKvPrec === 'q8' && nextKvPrec === 'bf16') estKv /= 0.56;
      }
      const prevPool = effectivePoolTokens(liveEng.slots, liveEng.capacity, liveEng.total_capacity);
      const nextPool = effectivePoolTokens(pEff['total-slots'] ?? liveEng.slots, pEff['slot-capacity'] ?? liveEng.capacity, pEff['total-capacity'] ?? liveEng.total_capacity);
      if (estKv > 0 && prevPool > 0 && nextPool > 0 && prevPool !== nextPool) {
        estKv *= nextPool / prevPool;
      }
      estKv = Math.max(0, Math.round(estKv));
      if (Math.abs(estKv - kv) >= 64 * MIB) {
        const d = estKv - kv;
        totalDelta += d;
        deltaNotes.push(`KV ${fmtSignedBytes(d)}`);
        kv = estKv;
        mode = 'estimated';
      }

      const nextNgramOn = pEff['ngram-in-ram'] === 'on';
      const knownNgramBytes = liveEng.ngram_bytes || profile?.ngram_bytes || 0;
      if (preview.arch !== 'mistral5' && knownNgramBytes > 0 && nextNgramOn !== Boolean(liveEng.ngram_in_ram)) {
        const nextNgram = nextNgramOn ? knownNgramBytes : 0;
        const d = nextNgram - ngram;
        totalDelta += d;
        deltaNotes.push(`N-gram ${fmtSignedBytes(d)}`);
        ngram = nextNgram;
        ngramDetail = nextNgramOn ? 'Estimated full table in RAM' : 'Disabled (disk + LRU cache)';
        mode = 'estimated';
      }

      const nextPc = String(pEff['prompt-cache'] ?? '').toLowerCase();
      if (nextPc === 'off' && promptCache > 0) {
        totalDelta -= promptCache;
        deltaNotes.push(`Prompt cache ${fmtSignedBytes(-promptCache)}`);
        promptCache = 0;
        mode = 'estimated';
      }

      const nextLora = String(pEff.lora ?? '').trim().toLowerCase();
      if ((nextLora === '' || nextLora === 'off') && lora > 0) {
        totalDelta -= lora;
        deltaNotes.push(`LoRA ${fmtSignedBytes(-lora)}`);
        lora = 0;
        mode = 'estimated';
      }
    } else if (memory?.engine_running && !liveEng) {
      // Engine process is alive (starting up or older binary without /memory):
      // sysOther (MemTotal - MemAvailable) already includes whatever it allocated —
      // never stack profile.weights_bytes on top or we double-count the model!
      mode = 'loading';
      deltaNotes.push('Waiting for engine /memory — host usage already includes allocated model memory');
    } else if (profile) {
      // Stopped (or previewing a different profile while another engine's exact usage is subtracted):
      // show disk weight + n-gram estimates on top of non-engine host usage.
      mode = 'estimated';
      weights = profile.weights_bytes ?? 0;
      if (preview.arch !== 'mistral5' && pEff['ngram-in-ram'] === 'on' && profile.ngram_bytes) {
        ngram = profile.ngram_bytes;
        ngramDetail = 'Estimated full table in RAM';
      }
      if (weights > 0) {
        deltaNotes.push('Weights & n-gram from profile files (KV/scratch shown when running)');
      }
    }
  } else if (memory?.engine_running && !liveEng) {
    mode = 'loading';
    deltaNotes.push('Waiting for engine /memory — host usage already includes allocated model memory');
  } else if (liveEng) {
    weights = liveEng.weights_bytes ?? 0;
    kv = liveEng.kv_bytes ?? 0;
    const pool = effectivePoolTokens(liveEng.slots, liveEng.capacity, liveEng.total_capacity);
    if (liveEng.slots > 0 && liveEng.capacity > 0) {
      kvDetail = `${liveEng.slots} ${liveEng.slots === 1 ? 'slot' : 'slots'} · max ${count(liveEng.capacity)}/slot${pool > 0 ? ` · ${count(pool)} pool` : ''}${liveEng.kv_cache ? ` · ${liveEng.kv_cache}` : ''}`;
    }
    const ngramFull = liveEng.ngram_in_ram ? (liveEng.ngram_bytes ?? 0) : 0;
    const ngramRow = liveEng.ngram_row_cache_bytes ?? 0;
    ngram = ngramFull + ngramRow;
    if (liveEng.ngram_in_ram) ngramDetail = 'Full n-gram table resident in anonymous RAM';
    else if (ngramRow > 0) ngramDetail = 'PLE n-gram LRU row cache in host RAM';
    promptCache = (liveEng.prompt_cache_ram_bytes ?? 0) + (liveEng.prompt_cache_spare_bytes ?? 0);
    const pcParts = [];
    if (liveEng.prompt_cache_ram_entries > 0) pcParts.push(`${liveEng.prompt_cache_ram_entries} RAM ${liveEng.prompt_cache_ram_entries === 1 ? 'entry' : 'entries'}`);
    if (liveEng.prompt_cache_spare_bytes > 0) pcParts.push(`incl. ${fmtBytes(liveEng.prompt_cache_spare_bytes)} spare`);
    if (liveEng.prompt_cache_disk_bytes > 0) pcParts.push(`${fmtBytes(liveEng.prompt_cache_disk_bytes)} on disk`);
    promptCacheDetail = pcParts.join(' · ');
    rabitqMtp = liveEng.rabitq_mtp_bytes ?? 0;
    lora = (liveEng.lora_bytes ?? 0) + (liveEng.lora_scratch_bytes ?? 0);
    if (lora > 0 && liveEng.lora_scratch_bytes > 0) {
      loraDetail = `${fmtBytes(liveEng.lora_bytes)} weights · ${fmtBytes(liveEng.lora_scratch_bytes)} scratch`;
    }
    vision = liveEng.vision_bytes ?? 0;
    otherGpu = liveEng.other_gpu_bytes ?? 0;
  }

  const fafTotal = weights + kv + ngram + promptCache + rabitqMtp + lora + vision + otherGpu;
  const usedRaw = fafTotal + sysOther;
  const overSubscribed = usedRaw > total;
  const free = Math.max(0, total - usedRaw);
  const scaleDenom = overSubscribed ? usedRaw : total;

  const rawSegments = [
    { id: 'weights', label: 'Weights', bytes: weights, color: 'md.primary', detail: 'Packed .faf weights mapped in unified memory' },
    { id: 'kv', label: 'KV / State', bytes: kv, color: 'md.secondary', detail: kvDetail || 'Attention KV pool & recurrent state buffers' },
    { id: 'ngram', label: 'N-gram', bytes: ngram, color: 'md.chart6', detail: ngramDetail || 'PLE n-gram lookup memory' },
    { id: 'prompt_cache', label: 'Prompt cache', bytes: promptCache, color: 'md.chart4', detail: promptCacheDetail || 'RAM-tier reusable conversation prefixes' },
    { id: 'rabitq', label: 'MTP / RaBitQ', bytes: rabitqMtp, color: 'md.info', detail: 'Speculative draft head & Split-RaBitQ verifier' },
    { id: 'lora', label: 'LoRA', bytes: lora, color: 'md.chart5', detail: loraDetail || 'Adapter weights & per-slot scratch' },
    { id: 'vision', label: 'Vision', bytes: vision, color: 'md.tertiary', detail: 'Vision tower weights & workspace' },
    { id: 'other_gpu', label: 'GPU scratch', bytes: otherGpu, color: 'md.chart8', detail: 'Compute workspaces, activations, logits & norms' },
    { id: 'system', label: mode === 'loading' ? 'In use (host + engine)' : 'System & other', bytes: sysOther, color: 'system', detail: mode === 'loading' ? 'Total used host RAM, including memory already allocated by the starting engine' : 'Kernel, desktop, page buffers & other processes' },
  ].filter((s) => s.bytes > 0);

  return {
    mode,
    total,
    usedRaw,
    fafTotal,
    free,
    overSubscribed,
    scaleDenom,
    margin,
    segments: rawSegments,
    deltaNotes,
    totalDelta,
    belowMargin: margin > 0 && free < margin,
    degradedSpares: Boolean(liveEng?.spares_off),
    degradedRamTier: Boolean(liveEng?.ram_tier_off),
  };
}

export default function MemoryBar({ memory, preview = null, compact = false }) {
  const model = buildModel(memory, preview);
  if (!model) return null;

  const {
    mode,
    total,
    usedRaw,
    free,
    overSubscribed,
    scaleDenom,
    margin,
    segments,
    deltaNotes,
    belowMargin,
    degradedSpares,
    degradedRamTier,
  } = model;

  const marginLeftPct = margin > 0 && margin < total ? Math.max(2, Math.min(98, ((total - margin) / scaleDenom) * 100)) : null;
  const resolveColor = (theme, role) => {
    const c = theme.vars.palette.md;
    if (role === 'system') return mix(c.onSurface, 34);
    const key = role.split('.')[1];
    return c[key] ?? c.outline;
  };

  return (
    <Box
      component="section"
      aria-label="Unified memory breakdown"
      sx={[
        cardSurface('neutral'),
        {
          px: compact ? { xs: 1.5, sm: 2 } : { xs: 2, sm: 2.5 },
          py: compact ? { xs: 1.25, sm: 1.5 } : { xs: 1.75, sm: 2 },
          borderRadius: compact ? '16px' : '20px',
          display: 'flex',
          flexDirection: 'column',
          gap: compact ? 1 : 1.25,
        },
      ]}
    >
      {/* Header */}
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'baseline', justifyContent: 'space-between', gap: 1 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, minWidth: 0 }}>
          <Typography variant={compact ? 'subtitle2' : 'h6'} component="h3" sx={{ fontWeight: 700, lineHeight: 1.2 }}>
            {compact ? 'Memory budget' : 'Unified memory'}
          </Typography>
          {mode === 'live' && (
            <Chip
              size="small"
              label="Live"
              sx={{
                height: 20,
                fontSize: '0.6875rem',
                fontWeight: 700,
                bgcolor: 'md.successContainer',
                color: 'md.onSuccessContainer',
                '& .MuiChip-label': { px: 1 },
              }}
            />
          )}
          {mode === 'estimated' && (
            <Chip
              size="small"
              label="Estimated"
              sx={{
                height: 20,
                fontSize: '0.6875rem',
                fontWeight: 700,
                bgcolor: 'md.warningContainer',
                color: 'md.onWarningContainer',
                '& .MuiChip-label': { px: 1 },
              }}
            />
          )}
          {mode === 'loading' && (
            <Chip
              size="small"
              label="Loading"
              sx={{
                height: 20,
                fontSize: '0.6875rem',
                fontWeight: 700,
                bgcolor: 'md.infoContainer',
                color: 'md.onInfoContainer',
                '& .MuiChip-label': { px: 1 },
              }}
            />
          )}
          {(degradedSpares || degradedRamTier) && (
            <Chip
              size="small"
              label={degradedRamTier ? 'RAM tier off' : 'Spares off'}
              sx={{
                height: 20,
                fontSize: '0.6875rem',
                fontWeight: 600,
                bgcolor: 'md.errorContainer',
                color: 'md.onErrorContainer',
                '& .MuiChip-label': { px: 1 },
              }}
            />
          )}
        </Box>

        <Typography
          variant={compact ? 'caption' : 'body2'}
          sx={{ fontFamily: mono, fontVariantNumeric: 'tabular-nums', color: 'md.onSurfaceVariant', whiteSpace: 'nowrap' }}
        >
          <Box component="span" sx={{ fontWeight: 700, color: overSubscribed ? 'md.error' : 'md.onSurface' }}>
            {fmtBytes(usedRaw)}
          </Box>
          {' / '}
          {fmtBytes(total)}
          {' · '}
          <Box component="span" sx={{ fontWeight: 600, color: belowMargin ? 'md.warning' : 'md.onSurfaceVariant' }}>
            {overSubscribed ? `over by ${fmtBytes(usedRaw - total)}` : `${fmtBytes(free)} free`}
          </Box>
        </Typography>
      </Box>

      {/* Stacked bar + ram-margin threshold marker */}
      <Box sx={{ position: 'relative', pt: marginLeftPct != null ? 0.5 : 0, pb: marginLeftPct != null ? 0.5 : 0 }}>
        <Box
          role="img"
          aria-label={`Memory usage: ${fmtBytes(usedRaw)} of ${fmtBytes(total)}`}
          sx={{
            display: 'flex',
            alignItems: 'stretch',
            height: compact ? 16 : 22,
            borderRadius: compact ? '8px' : '11px',
            overflow: 'hidden',
            bgcolor: 'md.surfaceContainerHigh',
            boxShadow: (theme) => `inset 0 0 0 1px ${theme.vars.palette.md.outlineVariant}`,
          }}
        >
          {segments.map((seg) => {
            const pct = (seg.bytes / scaleDenom) * 100;
            const share = (seg.bytes / total) * 100;
            const tip = (
              <Box sx={{ p: 0.25 }}>
                <Typography variant="caption" component="div" sx={{ fontWeight: 700 }}>
                  {seg.label} — {fmtBytes(seg.bytes)} ({share.toFixed(1)}%)
                </Typography>
                {seg.detail && (
                  <Typography variant="caption" component="div" sx={{ opacity: 0.85, maxWidth: 260 }}>
                    {seg.detail}
                  </Typography>
                )}
              </Box>
            );
            return (
              <Tooltip key={seg.id} title={tip} arrow placement="top" enterTouchDelay={0}>
                <Box
                  sx={(theme) => ({
                    width: `${pct}%`,
                    minWidth: pct > 0.15 ? 3 : 0,
                    bgcolor: resolveColor(theme, seg.color),
                    borderRight: `1.5px solid ${theme.vars.palette.md.surfaceContainerLow}`,
                    transition: 'width 260ms cubic-bezier(.2, 0, 0, 1)',
                    '&:last-of-type': { borderRight: 'none' },
                    '&:hover': { filter: 'brightness(1.12)' },
                  })}
                />
              </Tooltip>
            );
          })}
          {!overSubscribed && free > 0 && (
            <Tooltip
              title={
                <Box sx={{ p: 0.25 }}>
                  <Typography variant="caption" component="div" sx={{ fontWeight: 700 }}>
                    Free (MemAvailable) — {fmtBytes(free)} ({((free / total) * 100).toFixed(1)}%)
                  </Typography>
                  {margin > 0 && (
                    <Typography variant="caption" component="div" sx={{ opacity: 0.85 }}>
                      Headroom above {fmtBytes(margin)} margin: {fmtBytes(Math.max(0, free - margin))}
                    </Typography>
                  )}
                </Box>
              }
              arrow
              placement="top"
              enterTouchDelay={0}
            >
              <Box sx={{ flex: 1, minWidth: 0 }} />
            </Tooltip>
          )}
        </Box>

        {marginLeftPct != null && (
          <Tooltip
            title={`RAM margin: ${fmtBytes(margin)}. Prompt cache stops growing and evicts to disk when free RAM drops below this line.`}
            arrow
            placement="top"
            enterTouchDelay={0}
          >
            <Box
              aria-hidden
              sx={(theme) => ({
                position: 'absolute',
                top: 0,
                bottom: 0,
                left: `${marginLeftPct}%`,
                width: '2px',
                transform: 'translateX(-1px)',
                borderLeft: `2px dashed ${belowMargin ? theme.vars.palette.md.warning : theme.vars.palette.md.onSurface}`,
                opacity: belowMargin ? 0.95 : 0.65,
                cursor: 'help',
                zIndex: 2,
              })}
            />
          </Tooltip>
        )}
      </Box>

      {/* Legend */}
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', columnGap: compact ? 1.5 : 2, rowGap: 0.5 }}>
        {segments.map((seg) => {
          const share = (seg.bytes / total) * 100;
          return (
            <Tooltip key={seg.id} title={seg.detail || seg.label} arrow placement="bottom">
              <Box
                sx={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 0.625,
                  fontSize: compact ? '0.72rem' : '0.78rem',
                  color: 'md.onSurfaceVariant',
                  fontVariantNumeric: 'tabular-nums',
                  lineHeight: 1.3,
                }}
              >
                <Box
                  component="span"
                  sx={(theme) => ({
                    width: 8,
                    height: 8,
                    borderRadius: '50%',
                    bgcolor: resolveColor(theme, seg.color),
                    flexShrink: 0,
                  })}
                />
                <Box component="span" sx={{ color: 'md.onSurface', fontWeight: 500 }}>
                  {seg.label}
                </Box>
                <Box component="span" sx={{ fontFamily: mono, fontSize: compact ? '0.7rem' : '0.75rem' }}>
                  {fmtBytes(seg.bytes)}
                  {!compact && ` (${share.toFixed(0)}%)`}
                </Box>
              </Box>
            </Tooltip>
          );
        })}
        <Box
          sx={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 0.625,
            fontSize: compact ? '0.72rem' : '0.78rem',
            color: 'md.onSurfaceVariant',
            fontVariantNumeric: 'tabular-nums',
            lineHeight: 1.3,
          }}
        >
          <Box
            component="span"
            sx={(theme) => ({
              width: 8,
              height: 8,
              borderRadius: '50%',
              bgcolor: theme.vars.palette.md.surfaceContainerHigh,
              boxShadow: `inset 0 0 0 1px ${theme.vars.palette.md.outlineVariant}`,
              flexShrink: 0,
            })}
          />
          <Box component="span">Free</Box>
          <Box component="span" sx={{ fontFamily: mono, fontSize: compact ? '0.7rem' : '0.75rem' }}>
            {fmtBytes(free)}
          </Box>
        </Box>
        {margin > 0 && (
          <Box
            sx={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 0.625,
              ml: { sm: 'auto' },
              fontSize: compact ? '0.7rem' : '0.75rem',
              color: belowMargin ? 'md.warning' : 'md.onSurfaceVariant',
              fontFamily: mono,
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            <Box
              component="span"
              sx={(theme) => ({
                width: 0,
                height: 10,
                borderLeft: `2px dashed ${belowMargin ? theme.vars.palette.md.warning : theme.vars.palette.md.onSurface}`,
                opacity: 0.7,
              })}
            />
            margin {fmtBytes(margin)}
          </Box>
        )}
      </Box>

      {(deltaNotes.length > 0 || belowMargin) && (
        <Typography
          variant="caption"
          sx={{
            color: belowMargin ? 'md.warning' : 'md.onSurfaceVariant',
            fontWeight: belowMargin ? 600 : 400,
          }}
        >
          {belowMargin && `Free RAM (${fmtBytes(free)}) is below the ${fmtBytes(margin)} margin — prompt cache will evict to disk. `}
          {deltaNotes.join(' · ')}
        </Typography>
      )}
    </Box>
  );
}

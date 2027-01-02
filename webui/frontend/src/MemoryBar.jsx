import Box from '@mui/material/Box';
import Chip from '@mui/material/Chip';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useEffect, useMemo, useRef, useState } from 'react';
import { cardSurface, mix, mono } from './theme.jsx';
import { api, count, usePoll } from './util.js';

const GIB = 2 ** 30;
const MIB = 2 ** 20;
const KV_PAGE_SIZE = 256;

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

const align256 = (v) => Math.ceil(v / 256) * 256;

// Exact KvPagePool::bytes_per_page() math from runtime/kv_page_pool.cpp + kernels/kv8.hip.
const DEFAULT_NGRAM_CACHE_ROWS = 16777216;
const ARCH_SPECS = {
  mistral5: { nAttn: 8, W: 256, qsaD: 128, qsaKeysPerPage: 256, fixedPerSlot: 50 * MIB, rabitqMtp: 262 * MIB, scratch: 2.4 * GIB, ngramRowBytes: 0 },
  qwen4exp: { nAttn: 12, W: 512, qsaD: 128, qsaKeysPerPage: 64, fixedPerSlot: 160 * MIB, rabitqMtp: 500 * MIB, scratch: 2.5 * GIB, ngramRowBytes: 191 },
  qwen4moe: { nAttn: 10, W: 512, qsaD: 128, qsaKeysPerPage: 64, fixedPerSlot: 110 * MIB, rabitqMtp: 460 * MIB, scratch: 2.2 * GIB, ngramRowBytes: 159 },
};

function estimateNgramRowCacheBytes(arch, rawRows) {
  const sp = ARCH_SPECS[arch];
  if (!sp || !sp.ngramRowBytes) return 0;
  const n = rawRows !== undefined && String(rawRows).trim() !== '' ? Number(rawRows) : DEFAULT_NGRAM_CACHE_ROWS;
  if (!Number.isFinite(n) || n <= 0) return 0;
  return Math.round(n * sp.ngramRowBytes);
}

function kv8Bytes(cap, W) {
  return cap * W * 2 + (cap / 32) * W * 4 + cap * (W / 32) * 4;
}

function bf16zPlaneBytes(W) {
  return 16 + KV_PAGE_SIZE * W + (KV_PAGE_SIZE * W) / 2 + KV_PAGE_SIZE * 8 + 256 * 4;
}

function kvPageBytes(arch, kvPrec, useMtp = true) {
  const sp = ARCH_SPECS[arch];
  if (!sp) return 0;
  const kvMode = String(kvPrec || '').toLowerCase();
  const q8 = kvMode === 'q8';
  const bf16z = kvMode === 'bf16z';
  const e = 2; // BF16
  let cur = 0;
  if (q8) {
    const sz = kv8Bytes(KV_PAGE_SIZE, sp.W);
    for (let i = 0; i < sp.nAttn; i++) cur = align256(cur) + sz;
  } else if (bf16z) {
    const sz = bf16zPlaneBytes(sp.W);
    for (let i = 0; i < sp.nAttn; i++) {
      cur = align256(cur) + sz;
      cur = align256(cur) + sz;
    }
  } else {
    const sz = KV_PAGE_SIZE * sp.W * e;
    for (let i = 0; i < sp.nAttn; i++) {
      cur = align256(cur) + sz;
      cur = align256(cur) + sz;
    }
  }
  const bkSz = sp.qsaKeysPerPage * sp.qsaD * e;
  for (let i = 0; i < sp.nAttn; i++) cur = align256(cur) + bkSz;
  if (useMtp) {
    // mtp_bf16z defaults to false across all models pending multi-domain MTP K/V histogram sweep + auto-grace.
    const mtpKvSz = KV_PAGE_SIZE * sp.W * e;
    cur = align256(cur) + mtpKvSz;
    cur = align256(cur) + mtpKvSz;
    cur = align256(cur) + bkSz;
  }
  return align256(cur);
}

function bf16zExtraBytes(arch, pages, useMtp = true) {
  const sp = ARCH_SPECS[arch];
  if (!sp || pages <= 0) return 0;
  const planes = sp.nAttn * 2;
  const maxSlots = Math.max(16, Math.ceil((pages * planes) / 64));
  const rawSlab = maxSlots * KV_PAGE_SIZE * sp.W * 2;
  const stageRows = arch === 'mistral5' ? 262144 : 65536;
  const stageBuf = 2 * stageRows * sp.W * 2;
  return rawSlab + stageBuf;
}

function estimateKvBytes(arch, kvPrec, poolTokens, slots, useMtp = true) {
  const sp = ARCH_SPECS[arch];
  if (!sp || poolTokens <= 0) return 0;
  const pages = Math.ceil(poolTokens / KV_PAGE_SIZE);
  const slotCount = Math.max(1, Number(slots) || 1);
  const extra = String(kvPrec || '').toLowerCase() === 'bf16z' ? bf16zExtraBytes(arch, pages, useMtp) : 0;
  return pages * kvPageBytes(arch, kvPrec, useMtp) + extra + slotCount * sp.fixedPerSlot;
}

function scaleKvBytes(baseKv, arch, prevKvPrec, nextKvPrec, prevPool, nextPool, prevMtp = true, nextMtp = true) {
  if (baseKv <= 0) return 0;
  const pPrev = kvPageBytes(arch, prevKvPrec, prevMtp);
  const pNext = kvPageBytes(arch, nextKvPrec, nextMtp);
  let est = baseKv;
  if (pPrev > 0 && pNext > 0 && pPrev !== pNext) {
    est *= pNext / pPrev;
  } else if (prevKvPrec && nextKvPrec && prevKvPrec !== nextKvPrec) {
    const ratio = (k) => (k === 'q8' ? 0.62 : k === 'bf16z' ? 0.78 : 1.0);
    est *= ratio(String(nextKvPrec).toLowerCase()) / ratio(String(prevKvPrec).toLowerCase());
  }
  if (prevPool > 0 && nextPool > 0 && prevPool !== nextPool) {
    est *= nextPool / prevPool;
  }
  return Math.max(0, Math.round(est));
}

function isEnabledSetting(val, fallback = true) {
  if (val == null || String(val).trim() === '') return fallback;
  const s = String(val).trim().toLowerCase();
  return s !== 'off' && s !== 'false' && s !== '0' && s !== 'none';
}

/**
 * Derive stacked bar segments + metadata from live /api/memory and optional
 * Settings preview overrides.
 */
function buildModel(memory, preview, idleSysBytes = 0) {
  const total = memory?.host?.total_bytes ?? 0;
  if (total <= 0) return null;

  const liveEng = memory?.engine_running && memory?.engine ? memory.engine : null;
  const hostUsedNow = Math.max(0, total - (memory?.host?.available_bytes ?? total));
  const isLoading = Boolean(memory?.engine_running && !liveEng);
  // While starting up, /memory isn't answering yet so memory.system_other_bytes includes
  // the partially loaded engine. Anchor system RAM to the last non-loading baseline so
  // the colored target bar stays stable instead of turning grey or dropping/jumping!
  const sysOther = isLoading
    ? (idleSysBytes > 0 ? idleSysBytes : Math.min(hostUsedNow, 6 * GIB))
    : (memory?.system_other_bytes ?? hostUsedNow);

  let mode = liveEng ? 'live' : isLoading ? 'loading' : 'host';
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
    const arch = preview.arch;
    const sp = ARCH_SPECS[arch];
    const isSameRunning = Boolean(liveEng && preview.isRunningProfile);
    const snap = !isSameRunning && profile?.name ? memory?.snapshots?.[profile.name] : null;
    const fileSizes = profile?.name ? memory?.file_sizes?.[profile.name] : null;

    if (pEff['prompt-cache-ram-margin-gib'] !== undefined && String(pEff['prompt-cache-ram-margin-gib']).trim() !== '') {
      const m = Number(pEff['prompt-cache-ram-margin-gib']);
      if (Number.isFinite(m) && m >= 0) margin = m * GIB;
    }

    const nextKvPrec = String(pEff['kv-cache'] ?? '').toLowerCase() || (isSameRunning ? liveEng.kv_cache : snap?.kv_cache) || 'bf16z';
    const nextSlots = pEff['total-slots'] ?? (isSameRunning ? liveEng.slots : snap?.slots ?? profile?.slots) ?? 4;
    const nextCap = pEff['slot-capacity'] ?? (isSameRunning ? liveEng.capacity : snap?.capacity ?? profile?.capacity) ?? 262144;
    const nextTotalCap = pEff['total-capacity'] ?? (isSameRunning ? liveEng.total_capacity : snap?.total_capacity ?? profile?.total_capacity) ?? 0;
    const nextPool = effectivePoolTokens(nextSlots, nextCap, nextTotalCap);
    const nextMtp = isEnabledSetting(pEff.mtp, true);
    const nextNgramOn = pEff['ngram-in-ram'] === 'on';
    const nextLoraOn = isEnabledSetting(pEff.lora, false);
    const nextVisionOn = isEnabledSetting(pEff.vision, false);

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

      const prevKvPrec = (liveEng.kv_cache || '').toLowerCase();
      const prevPool = effectivePoolTokens(liveEng.slots, liveEng.capacity, liveEng.total_capacity);
      const estKv = scaleKvBytes(kv, arch, prevKvPrec, nextKvPrec, prevPool, nextPool, true, nextMtp);
      if (Math.abs(estKv - kv) >= 64 * MIB) {
        const d = estKv - kv;
        totalDelta += d;
        deltaNotes.push(`KV ${fmtSignedBytes(d)}`);
        kv = estKv;
        mode = 'estimated';
      }

      const knownNgramBytes = liveEng.ngram_bytes || profile?.ngram_bytes || fileSizes?.ngram_bytes || 0;
      const rawCacheRows = pEff['ngram-cache-rows'];
      const estRowCache = estimateNgramRowCacheBytes(arch, rawCacheRows);
      if (arch !== 'mistral5' && nextNgramOn !== Boolean(liveEng.ngram_in_ram)) {
        const nextNgram = nextNgramOn ? knownNgramBytes : estRowCache;
        if (nextNgram !== ngram) {
          const d = nextNgram - ngram;
          totalDelta += d;
          deltaNotes.push(`N-gram ${fmtSignedBytes(d)}`);
          ngram = nextNgram;
          ngramDetail = nextNgramOn
            ? 'Full n-gram table in RAM'
            : `LRU row cache (${count(rawCacheRows !== undefined && String(rawCacheRows).trim() !== '' ? Number(rawCacheRows) : DEFAULT_NGRAM_CACHE_ROWS)} rows in RAM)`;
          mode = 'estimated';
        }
      } else if (arch !== 'mistral5' && !nextNgramOn && !liveEng.ngram_in_ram && rawCacheRows !== undefined && Math.abs(estRowCache - ngram) >= 64 * MIB) {
        const d = estRowCache - ngram;
        totalDelta += d;
        deltaNotes.push(`N-gram cache ${fmtSignedBytes(d)}`);
        ngram = estRowCache;
        ngramDetail = `LRU row cache (${count(Number(rawCacheRows))} rows in RAM)`;
        mode = 'estimated';
      }

      const nextPc = String(pEff['prompt-cache'] ?? '').toLowerCase();
      if (nextPc === 'off' && promptCache > 0) {
        totalDelta -= promptCache;
        deltaNotes.push(`Prompt cache ${fmtSignedBytes(-promptCache)}`);
        promptCache = 0;
        mode = 'estimated';
      }

      if (!nextLoraOn && lora > 0) {
        totalDelta -= lora;
        deltaNotes.push(`LoRA ${fmtSignedBytes(-lora)}`);
        lora = 0;
        mode = 'estimated';
      }

      if (!nextVisionOn && vision > 0) {
        totalDelta -= vision;
        deltaNotes.push(`Vision ${fmtSignedBytes(-vision)}`);
        vision = 0;
        mode = 'estimated';
      }
      if (nextPool > 0) {
        kvDetail = `${nextSlots} ${Number(nextSlots) === 1 ? 'slot' : 'slots'} · ${count(nextPool)} pool · ${nextKvPrec}`;
      }
    } else if (snap) {
      // Stopped OR actively starting: keep the full colored target breakdown from last run + live deltas.
      mode = isLoading ? 'loading' : 'estimated';
      weights = profile?.weights_bytes ?? snap.weights_bytes ?? 0;
      const snapPool = effectivePoolTokens(snap.slots, snap.capacity, snap.total_capacity);
      const snapKvPrec = (snap.kv_cache || 'bf16').toLowerCase();
      kv = scaleKvBytes(snap.kv_bytes ?? 0, arch, snapKvPrec, nextKvPrec, snapPool, nextPool, true, nextMtp);
      kvDetail = `Predicted (${nextSlots} ${Number(nextSlots) === 1 ? 'slot' : 'slots'} · ${count(nextPool)} pool · ${nextKvPrec})`;

      if (arch !== 'mistral5') {
        if (nextNgramOn) {
          ngram = profile?.ngram_bytes || snap.ngram_bytes || fileSizes?.ngram_bytes || 0;
          ngramDetail = 'Full n-gram table in RAM';
        } else {
          const rawCacheRows = pEff['ngram-cache-rows'];
          const rowsNum = rawCacheRows !== undefined && String(rawCacheRows).trim() !== '' ? Number(rawCacheRows) : DEFAULT_NGRAM_CACHE_ROWS;
          ngram = !snap.ngram_in_ram && snap.ngram_row_cache_bytes > 0 && rawCacheRows === undefined
            ? snap.ngram_row_cache_bytes
            : estimateNgramRowCacheBytes(arch, rawCacheRows);
          ngramDetail = ngram > 0 ? `LRU row cache (${count(rowsNum)} rows in RAM)` : '';
        }
      }

      rabitqMtp = snap.rabitq_mtp_bytes ?? (nextMtp && sp ? sp.rabitqMtp : 0);
      if (nextLoraOn) {
        lora = (snap.lora_bytes || fileSizes?.lora_bytes || 0) + (snap.lora_scratch_bytes || 0);
        loraDetail = snap.lora_bytes > 0 ? 'From last run' : 'Estimated BF16 size from safetensors header';
      }
      if (nextVisionOn) {
        vision = snap.vision_bytes || fileSizes?.vision_bytes || 0;
      }
      otherGpu = snap.other_gpu_bytes ?? (sp ? sp.scratch : 0);
      if (!isLoading) {
        deltaNotes.push('Predicted from last run + current settings');
      }
    } else if (profile) {
      // Brand-new profile never started yet: analytical prediction from exact KvPagePool formula + file sizes.
      mode = isLoading ? 'loading' : 'estimated';
      weights = profile.weights_bytes ?? 0;
      if (sp && nextPool > 0) {
        kv = estimateKvBytes(arch, nextKvPrec, nextPool, nextSlots, nextMtp);
        kvDetail = `Estimated (${nextSlots} ${Number(nextSlots) === 1 ? 'slot' : 'slots'} · ${count(nextPool)} pool · ${nextKvPrec})`;
      }
      if (arch !== 'mistral5') {
        if (nextNgramOn && (profile.ngram_bytes || fileSizes?.ngram_bytes)) {
          ngram = profile.ngram_bytes || fileSizes.ngram_bytes;
          ngramDetail = 'Full n-gram table in RAM';
        } else if (!nextNgramOn) {
          const rawCacheRows = pEff['ngram-cache-rows'];
          const rowsNum = rawCacheRows !== undefined && String(rawCacheRows).trim() !== '' ? Number(rawCacheRows) : DEFAULT_NGRAM_CACHE_ROWS;
          ngram = estimateNgramRowCacheBytes(arch, rawCacheRows);
          ngramDetail = ngram > 0 ? `LRU row cache (${count(rowsNum)} rows in RAM)` : '';
        }
      }
      if (sp && nextMtp) rabitqMtp = sp.rabitqMtp;
      if (nextLoraOn && fileSizes?.lora_bytes) {
        lora = fileSizes.lora_bytes;
        loraDetail = 'Estimated BF16 size from safetensors header';
      }
      if (nextVisionOn && fileSizes?.vision_bytes) {
        vision = fileSizes.vision_bytes;
      }
      if (sp) otherGpu = sp.scratch;
      if (!isLoading) {
        deltaNotes.push('Estimated from profile settings (exact values saved after first start)');
      }
    }
  } else if (isLoading) {
    // Status page while loading: keep last snapshot colored if available.
    const activeSnap = memory?.snapshots && Object.values(memory.snapshots)[0];
    if (activeSnap) {
      weights = activeSnap.weights_bytes ?? 0;
      kv = activeSnap.kv_bytes ?? 0;
      ngram = activeSnap.ngram_in_ram ? (activeSnap.ngram_bytes ?? 0) : (activeSnap.ngram_row_cache_bytes ?? 0);
      rabitqMtp = activeSnap.rabitq_mtp_bytes ?? 0;
      lora = (activeSnap.lora_bytes ?? 0) + (activeSnap.lora_scratch_bytes ?? 0);
      vision = activeSnap.vision_bytes ?? 0;
      otherGpu = activeSnap.other_gpu_bytes ?? 0;
    }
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
  // When loading with a target breakdown, keep the full colored target bar steady and show a live allocation marker.
  const effectiveUsed = isLoading && fafTotal === 0 ? hostUsedNow : fafTotal + sysOther;
  const usedRaw = effectiveUsed;
  const overSubscribed = usedRaw > total;
  const free = Math.max(0, total - usedRaw);
  const scaleDenom = overSubscribed ? usedRaw : total;
  if (isLoading) {
    deltaNotes.unshift(`In RAM: ${fmtBytes(hostUsedNow)} of ~${fmtBytes(usedRaw)} (incl. system)`);
  }

  const rawSegments = [
    { id: 'weights', label: 'Weights', bytes: weights, color: 'md.primary', detail: 'Packed .faf weights mapped in unified memory' },
    { id: 'kv', label: 'KV / State', bytes: kv, color: 'md.secondary', detail: kvDetail || 'Attention KV pool & recurrent state buffers' },
    { id: 'ngram', label: ngramDetail.startsWith('LRU') ? 'N-gram cache' : 'N-gram', bytes: ngram, color: 'md.chart6', detail: ngramDetail || 'PLE n-gram lookup memory' },
    { id: 'prompt_cache', label: 'Prompt cache', bytes: promptCache, color: 'md.chart4', detail: promptCacheDetail || 'RAM-tier reusable conversation prefixes' },
    { id: 'rabitq', label: 'MTP / RaBitQ', bytes: rabitqMtp, color: 'md.info', detail: 'Speculative draft head & Split-RaBitQ verifier' },
    { id: 'lora', label: 'LoRA', bytes: lora, color: 'md.chart5', detail: loraDetail || 'Adapter weights & per-slot scratch' },
    { id: 'vision', label: 'Vision', bytes: vision, color: 'md.tertiary', detail: 'Vision tower weights & workspace' },
    { id: 'other_gpu', label: 'GPU scratch', bytes: otherGpu, color: 'md.chart8', detail: 'Compute workspaces, activations, logits & norms' },
    { id: 'system', label: isLoading && fafTotal === 0 ? 'In use (host + engine)' : 'System & other', bytes: isLoading && fafTotal === 0 ? hostUsedNow : sysOther, color: 'system', detail: isLoading && fafTotal === 0 ? 'Total used host RAM while starting' : 'Kernel, desktop, page buffers & other processes' },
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
    loadingProgressBytes: isLoading && fafTotal > 0 ? Math.min(hostUsedNow, scaleDenom) : null,
    degradedSpares: Boolean(liveEng?.spares_off),
    degradedRamTier: Boolean(liveEng?.ram_tier_off),
  };
}

export default function MemoryBar({ memory, preview = null, role = 'hero', onChangeMarginGiB = undefined }) {
  const idleSysRef = useRef(0);
  const barRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [hoverMargin, setHoverMargin] = useState(false);
  const liveEng = memory?.engine_running && memory?.engine ? memory.engine : null;
  const isLoading = Boolean(memory?.engine_running && !liveEng);
  useEffect(() => {
    if (!isLoading && memory?.system_other_bytes > 0) {
      idleSysRef.current = memory.system_other_bytes;
    }
  }, [isLoading, memory?.system_other_bytes]);

  const model = useMemo(
    () => buildModel(memory, preview, idleSysRef.current),
    [memory, preview],
  );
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
    loadingProgressBytes,
    degradedSpares,
    degradedRamTier,
  } = model;

  const loadingLeftPct = loadingProgressBytes != null ? Math.max(0, Math.min(100, (loadingProgressBytes / scaleDenom) * 100)) : null;
  const canDragMargin = typeof onChangeMarginGiB === 'function' && total > 0;
  const maxMarginGiB = Math.max(0, Math.floor(total / GIB));
  const marginGiB = Math.round(margin / GIB);
  const rawMarginPct = ((total - margin) / scaleDenom) * 100;
  const marginLeftPct =
    canDragMargin
      ? Math.max(1, Math.min(99, rawMarginPct))
      : margin > 0 && margin < total
        ? Math.max(2, Math.min(98, rawMarginPct))
        : null;

  const marginFromClientX = (clientX) => {
    const el = barRef.current;
    if (!el) return marginGiB;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return marginGiB;
    const fracFromRight = (rect.right - clientX) / rect.width;
    const val = Math.round((fracFromRight * scaleDenom) / GIB);
    return Math.max(0, Math.min(maxMarginGiB, val));
  };

  const handleMarginPointerDown = (e) => {
    if (!canDragMargin) return;
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    onChangeMarginGiB(marginFromClientX(e.clientX));
  };

  const handleMarginPointerMove = (e) => {
    if (!dragging || !canDragMargin) return;
    onChangeMarginGiB(marginFromClientX(e.clientX));
  };

  const handleMarginPointerUp = (e) => {
    if (!dragging) return;
    setDragging(false);
    if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleMarginKeyDown = (e) => {
    if (!canDragMargin) return;
    const step = e.shiftKey ? 4 : 1;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      onChangeMarginGiB(Math.min(maxMarginGiB, marginGiB + step));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      onChangeMarginGiB(Math.max(0, marginGiB - step));
    }
  };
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
        role === 'hero'
          ? (theme) => {
              const c = theme.vars.palette.md;
              return {
                background: `linear-gradient(90deg, color-mix(in srgb, ${c.heroAccent} 12%, ${c.surfaceContainerHigh}) 0%, ${c.surfaceContainerHigh} 38%, ${c.surfaceContainerHigh} 62%, color-mix(in srgb, ${c.prefillAccent} 12%, ${c.surfaceContainerHigh}) 100%) padding-box,
                             linear-gradient(90deg, ${mix(c.heroAccent, 68)} 0%, ${mix(c.secondary, 42)} 50%, ${mix(c.prefillAccent, 68)} 100%) border-box`,
                border: '1.5px solid transparent',
                '@media (forced-colors: active)': {
                  background: 'Canvas',
                  borderColor: 'CanvasText',
                },
              };
            }
          : cardSurface(role),
        {
          px: { xs: 2, sm: 2.5 },
          py: { xs: 1.5, sm: 1.75 },
          borderRadius: '20px',
          display: 'flex',
          flexDirection: 'column',
          gap: 1.125,
        },
      ]}
    >
      {/* Header */}
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'baseline', justifyContent: 'space-between', gap: 1 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, minWidth: 0 }}>
          <Typography variant="subtitle1" component="h3" sx={{ fontWeight: 700, lineHeight: 1.2 }}>
            Unified memory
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
              label="Estimated usage"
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
          variant="body2"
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
      <Box sx={{ position: 'relative', pt: loadingLeftPct != null ? 2.75 : marginLeftPct != null ? 0.5 : 0, pb: marginLeftPct != null ? 0.5 : 0 }}>
        <Box
          ref={barRef}
          role="img"
          aria-label={`Memory usage: ${fmtBytes(usedRaw)} of ${fmtBytes(total)}`}
          sx={{
            position: 'relative',
            display: 'flex',
            alignItems: 'stretch',
            height: 18,
            borderRadius: '9px',
            overflow: 'hidden',
            contain: 'layout paint',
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
          {loadingLeftPct != null && (
            <Box
              aria-hidden
              sx={(theme) => ({
                position: 'absolute',
                top: 0,
                bottom: 0,
                left: `${loadingLeftPct}%`,
                right: 0,
                bgcolor: mix(theme.vars.palette.md.surface, 58),
                pointerEvents: 'none',
              })}
            />
          )}
        </Box>

        {loadingLeftPct != null && (
          <>
            <Box
              aria-hidden
              sx={(theme) => ({
                position: 'absolute',
                top: 0,
                left: `${loadingLeftPct}%`,
                transform: loadingLeftPct < 10 ? 'translateX(0)' : loadingLeftPct > 90 ? 'translateX(-100%)' : 'translateX(-50%)',
                px: 0.75,
                py: '1px',
                borderRadius: '6px',
                bgcolor: theme.vars.palette.md.onSurface,
                color: theme.vars.palette.md.surface,
                fontFamily: mono,
                fontSize: '0.68rem',
                fontWeight: 700,
                lineHeight: 1.35,
                whiteSpace: 'nowrap',
                fontVariantNumeric: 'tabular-nums',
                pointerEvents: 'none',
                zIndex: 4,
              })}
            >
              {fmtBytes(loadingProgressBytes)} in RAM
            </Box>
            <Box
              aria-hidden
              sx={(theme) => ({
                position: 'absolute',
                top: 19,
                bottom: 0,
                left: `${loadingLeftPct}%`,
                width: '3px',
                transform: 'translateX(-1.5px)',
                borderRadius: '2px',
                bgcolor: theme.vars.palette.md.onSurface,
                boxShadow: `0 0 0 1px ${theme.vars.palette.md.surface}`,
                pointerEvents: 'none',
                zIndex: 3,
              })}
            />
          </>
        )}

        {marginLeftPct != null && (
          <Tooltip
            open={dragging ? false : undefined}
            title={
              canDragMargin
                ? `RAM margin: ${fmtBytes(margin)}. Drag (or use ←/→) to adjust. Prompt cache evicts to disk below this line.`
                : `RAM margin: ${fmtBytes(margin)}. Prompt cache stops growing and evicts to disk when free RAM drops below this line.`
            }
            arrow
            placement="top"
            enterTouchDelay={0}
          >
            <Box
              role={canDragMargin ? 'slider' : undefined}
              tabIndex={canDragMargin ? 0 : undefined}
              aria-label={canDragMargin ? 'RAM headroom margin (GiB)' : undefined}
              aria-valuemin={canDragMargin ? 0 : undefined}
              aria-valuemax={canDragMargin ? maxMarginGiB : undefined}
              aria-valuenow={canDragMargin ? marginGiB : undefined}
              aria-hidden={!canDragMargin}
              onPointerEnter={() => setHoverMargin(true)}
              onPointerLeave={() => setHoverMargin(false)}
              onPointerDown={handleMarginPointerDown}
              onPointerMove={handleMarginPointerMove}
              onPointerUp={handleMarginPointerUp}
              onPointerCancel={handleMarginPointerUp}
              onKeyDown={handleMarginKeyDown}
              sx={(theme) => ({
                position: 'absolute',
                top: loadingLeftPct != null ? 20 : -2,
                bottom: -2,
                left: `${marginLeftPct}%`,
                width: 18,
                transform: 'translateX(-50%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                cursor: canDragMargin ? (dragging ? 'grabbing' : 'ew-resize') : 'help',
                touchAction: canDragMargin ? 'none' : undefined,
                userSelect: 'none',
                borderRadius: '6px',
                outline: 'none',
                bgcolor:
                  canDragMargin && (hoverMargin || dragging)
                    ? mix(belowMargin ? theme.vars.palette.md.warning : theme.vars.palette.md.onSurface, 12)
                    : 'transparent',
                '&:focus-visible': canDragMargin
                  ? { boxShadow: `0 0 0 2px ${theme.vars.palette.md.primary}` }
                  : undefined,
                zIndex: 4,
              })}
            >
              <Box
                sx={(theme) => ({
                  width: 0,
                  height: '100%',
                  borderLeft: `${dragging || (canDragMargin && hoverMargin) ? 3 : 2}px dashed ${belowMargin ? theme.vars.palette.md.warning : theme.vars.palette.md.onSurface}`,
                  opacity: dragging || hoverMargin ? 1 : belowMargin ? 0.95 : 0.72,
                  pointerEvents: 'none',
                })}
              />
              {canDragMargin && dragging && (
                <Box
                  sx={(theme) => ({
                    position: 'absolute',
                    top: -22,
                    left: '50%',
                    transform: marginLeftPct < 10 ? 'translateX(-15%)' : marginLeftPct > 90 ? 'translateX(-85%)' : 'translateX(-50%)',
                    px: 0.75,
                    py: '1px',
                    borderRadius: '6px',
                    bgcolor: belowMargin ? theme.vars.palette.md.warning : theme.vars.palette.md.onSurface,
                    color: theme.vars.palette.md.surface,
                    fontFamily: mono,
                    fontSize: '0.68rem',
                    fontWeight: 700,
                    lineHeight: 1.35,
                    whiteSpace: 'nowrap',
                    fontVariantNumeric: 'tabular-nums',
                    pointerEvents: 'none',
                  })}
                >
                  margin {marginGiB}&nbsp;GiB
                </Box>
              )}
            </Box>
          </Tooltip>
        )}
      </Box>

      {/* Legend */}
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', columnGap: 1.75, rowGap: 0.5 }}>
        {segments.map((seg) => {
          const share = (seg.bytes / total) * 100;
          return (
            <Tooltip key={seg.id} title={seg.detail || seg.label} arrow placement="bottom">
              <Box
                sx={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 0.625,
                  fontSize: '0.76rem',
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
                <Box component="span" sx={{ fontFamily: mono, fontSize: '0.73rem' }}>
                  {fmtBytes(seg.bytes)} ({share.toFixed(0)}%)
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
            fontSize: '0.76rem',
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
          <Box component="span" sx={{ fontFamily: mono, fontSize: '0.73rem' }}>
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
              fontSize: '0.73rem',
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

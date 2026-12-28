// Official mascot Laf (pot1_derp_c, diagonal ↙ · · ↗ pupils).
// Pupil rotation is driven purely via SVG transform attributes on <g> refs (zero React re-renders).
import Box from '@mui/material/Box';
import { createContext, useCallback, useContext, useEffect, useId, useMemo, useRef, useState } from 'react';
import { mix } from './theme.jsx';

const DEG_PER_TOKEN = 36; // 10 tokens = 360°
const EXACT_RATE_KNEE = 25; // exact 36°/token up to 25 tok/s (2.5 rev/s)
const MAX_VISUAL_DEG_PER_SEC = 1260; // 3.5 rev/s (~210 RPM) cap avoids 60 Hz aliasing

const LafContext = createContext(null);

// Distinct, smooth loading moves shuffled without immediate repeats (no frantic jitter).
const LOADING_MOVES = ['gentleHop', 'lookAround', 'waddle', 'curiousStretch', 'breather'];

function pickLoadingMove(prev) {
  const pool = LOADING_MOVES.filter((m) => m !== prev);
  const name = pool[Math.floor(Math.random() * pool.length)];
  const dir = Math.random() < 0.5 ? -1 : 1;
  const durations = {
    gentleHop: 1.15 + Math.random() * 0.25,
    lookAround: 1.85 + Math.random() * 0.45,
    waddle: 1.55 + Math.random() * 0.35,
    curiousStretch: 1.5 + Math.random() * 0.35,
    breather: 0.75 + Math.random() * 0.55,
  };
  return { name, dir, t: 0, dur: durations[name], pause: 0.32 + Math.random() * 0.45 };
}

function evalLoadingMove(move) {
  const u = Math.min(1, Math.max(0, move.t / move.dur));
  const d = move.dir;
  let tx = 0;
  let ty = 0;
  let sq = 0;
  let tilt = 0;
  let eyeL = 0;
  let eyeR = 0;

  switch (move.name) {
    case 'gentleHop': {
      if (u < 0.22) {
        // Soft anticipation crouch
        const p = u / 0.22;
        sq = Math.sin(p * Math.PI) * 0.06;
      } else if (u < 0.68) {
        // Single clean buoyant hop
        const p = (u - 0.22) / 0.46;
        const arc = Math.sin(p * Math.PI);
        ty = -arc * 4.8;
        sq = -arc * 0.055;
        tilt = arc * 5.0 * d;
        eyeL = arc * 16 * d;
        eyeR = arc * 12 * d;
      } else {
        // Soft cushioned landing
        const p = (u - 0.68) / 0.32;
        sq = Math.sin(p * Math.PI) * 0.07;
      }
      break;
    }
    case 'lookAround': {
      const look = Math.sin(u * Math.PI * 2) * Math.sin(u * Math.PI);
      tilt = look * 7.5 * d;
      eyeL = look * 38 * d;
      eyeR = look * 34 * d;
      sq = Math.sin(u * Math.PI) * 0.02;
      break;
    }
    case 'waddle': {
      const env = Math.sin(u * Math.PI);
      const sway = Math.sin(u * Math.PI * 3);
      tx = sway * 1.8 * env * d;
      tilt = sway * 5.5 * env * d;
      ty = -Math.abs(sway) * 1.2 * env;
      eyeL = sway * 14 * env * d;
      eyeR = sway * 10 * env * d;
      break;
    }
    case 'curiousStretch': {
      const env = Math.sin(u * Math.PI);
      ty = -env * 2.0;
      sq = -env * 0.065;
      tilt = Math.sin(u * Math.PI) * 7.5 * d;
      eyeL = env * 22 * d;
      eyeR = env * 18 * d;
      break;
    }
    default: {
      // Calm breather with a gentle glance
      const b = Math.sin(u * Math.PI);
      sq = -b * 0.02;
      eyeL = b * 10 * d;
      eyeR = b * 8 * d;
      break;
    }
  }
  return { tx, ty, sq, tilt, eyeL, eyeR };
}

function formatBodyTx({ tx, ty, sq, tilt }) {
  if (Math.abs(tx) < 0.01 && Math.abs(ty) < 0.01 && Math.abs(sq) < 0.001 && Math.abs(tilt) < 0.02) {
    return '';
  }
  return `translate(${tx.toFixed(2)} ${ty.toFixed(2)}) translate(32 57) rotate(${tilt.toFixed(2)}) scale(${(1 + sq).toFixed(3)} ${(1 - sq).toFixed(3)}) translate(-32 -57)`;
}

function visualDegPerSec(tokPerSec) {
  if (!Number.isFinite(tokPerSec) || tokPerSec <= 0) return 0;
  if (tokPerSec <= EXACT_RATE_KNEE) return tokPerSec * DEG_PER_TOKEN;
  // Smooth monotonic ramp from 900 deg/s at 25 tok/s up to 1260 deg/s cap.
  const extra = Math.log1p((tokPerSec - EXACT_RATE_KNEE) / 20) * 185;
  return Math.min(MAX_VISUAL_DEG_PER_SEC, EXACT_RATE_KNEE * DEG_PER_TOKEN + extra);
}

function useReducedMotion() {
  const [reduced, setReduced] = useState(() =>
    typeof window !== 'undefined' ? window.matchMedia('(prefers-reduced-motion: reduce)').matches : false,
  );
  useEffect(() => {
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = (e) => setReduced(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);
  return reduced;
}

/**
 * Extracts total decode tokens and instantaneous decode tok/s from /api/metrics response.
 */
export function extractDecodeTelemetry(metricsReply) {
  const list = metricsReply?.metrics;
  if (!Array.isArray(list)) return { totalTokens: null, reportedRate: null };
  let totalTokens = null;
  let reportedRate = null;
  for (const m of list) {
    if (m.name === 'faf_agg_decode_tokens_total' && Number.isFinite(m.value)) {
      totalTokens = m.value;
    } else if (m.name === 'faf_wall_decode_tokens_per_second_60s' && Number.isFinite(m.value)) {
      reportedRate = m.value;
    }
  }
  return { totalTokens, reportedRate };
}

function shortestDelta(fromDeg, toDeg) {
  return ((((toDeg - fromDeg) % 360) + 540) % 360) - 180;
}

const LEFT_PUPIL_BASE_DEG = (Math.atan2(3.4, -4.3) * 180) / Math.PI; // ~ +141.7° (↙)
const RIGHT_PUPIL_BASE_DEG = (Math.atan2(-3.4, 4.3) * 180) / Math.PI; // ~ -38.3° (↗)

function cursorEyeTargets(entry, pointer, now) {
  if (!(pointer.active && now - pointer.lastMoveAt < 4000) || !entry.svg) return null;
  const rect = entry.svg.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const scaleX = rect.width / 56;
  const scaleY = rect.height / 50;
  const lCx = rect.left + (22.5 - 4) * scaleX;
  const lCy = rect.top + (32 - 12) * scaleY;
  const rCx = rect.left + (41.5 - 4) * scaleX;
  const rCy = rect.top + (32 - 12) * scaleY;
  const degL = (Math.atan2(pointer.y - lCy, pointer.x - lCx) * 180) / Math.PI;
  const degR = (Math.atan2(pointer.y - rCy, pointer.x - rCx) * 180) / Math.PI;
  return {
    wantL: degL - LEFT_PUPIL_BASE_DEG,
    // Subtle derpy offset so Laf stays charming without looking jittery.
    wantR: degR - RIGHT_PUPIL_BASE_DEG + 6,
  };
}

function formatEyeBlink(scaleY) {
  if (scaleY >= 0.995) return '';
  return `translate(0 32) scale(1 ${scaleY.toFixed(3)}) translate(0 -32)`;
}

/**
 * Drives every mounted LafMark:
 * - starting/stopping: randomized calm loading choreography + derpy cursor-tracking eyes
 * - running + decoding: body still, both eyes spin in lockstep at 10 tokens = 360°
 * - running + idle (0 tok/s): gentle breathing, natural blinks, and derpy cursor-tracking eyes
 * - stopped/offline/failed: settles cleanly to canonical ↙ · · ↗ and halts rAF
 */
export function LafProvider({ status, offline, telemetry, children }) {
  const reducedMotion = useReducedMotion();
  const [displayRate, setDisplayRate] = useState(0);

  const nodesRef = useRef(new Set());
  const pointerRef = useRef({ x: 0, y: 0, active: false, lastMoveAt: 0 });
  const stateRef = useRef({
    angle: 0,
    speed: 0, // current deg/s
    targetSpeed: 0, // desired deg/s from live token delta
    settling: false,
    settleStart: 0,
    settleTarget: 0,
    settleStartAt: 0,
    settleDuration: 0,
    settleKind: 'cubicOut', // 'cubicOut' (seamless from spin) | 'smoothstep' (from rock/slow)
    mode: 'idle', // 'spin' | 'rock' | 'idle'
    alive: false, // true while engine is running (enables subtle breathing/blinking/cursor-tracking)
    idlePhase: 0,
    nextBlinkAt: performance.now() + 3500 + Math.random() * 3500,
    blinkStartAt: 0,
    move: null,
    pose: { tx: 0, ty: 0, sq: 0, tilt: 0 },
    eyeL: 0,
    eyeR: 0,
    lastTokens: null,
    lastSampleAt: 0,
    lastTokenMoveAt: 0,
    lastFrameAt: 0,
    reducedMotion,
  });
  const rafRef = useRef(0);

  const applyEntry = useCallback((entry, leftDeg, rightDeg, bodyTx, blinkY) => {
    entry.curL = leftDeg;
    entry.curR = rightDeg;
    entry.blinkY = blinkY;
    entry.left?.setAttribute('transform', `rotate(${leftDeg.toFixed(2)} 22.5 32)`);
    entry.right?.setAttribute('transform', `rotate(${rightDeg.toFixed(2)} 41.5 32)`);
    const blinkTx = formatEyeBlink(blinkY);
    if (blinkTx) entry.eyes?.setAttribute('transform', blinkTx);
    else entry.eyes?.removeAttribute('transform');
    if (bodyTx) entry.body?.setAttribute('transform', bodyTx);
    else entry.body?.removeAttribute('transform');
    entry.svg?.setAttribute('data-laf-angle', ((((leftDeg % 360) + 360) % 360)).toFixed(1));
  }, []);

  const applyAngle = useCallback((deg) => {
    for (const entry of nodesRef.current) applyEntry(entry, deg, deg, '', 1);
  }, [applyEntry]);

  // Helper: relax any live per-entry eye/blink state smoothly toward target.
  const relaxBlink = (entry, target, k) => {
    const cur = entry.blinkY ?? 1;
    const next = cur + (target - cur) * k;
    return Math.abs(target - next) < 0.005 ? target : next;
  };

  useEffect(() => {
    const onMove = (e) => {
      const p = pointerRef.current;
      p.x = e.clientX;
      p.y = e.clientY;
      p.active = true;
      p.lastMoveAt = performance.now();
    };
    const onLeave = () => {
      pointerRef.current.active = false;
    };
    window.addEventListener('pointermove', onMove, { passive: true });
    document.addEventListener('mouseleave', onLeave);
    return () => {
      window.removeEventListener('pointermove', onMove);
      document.removeEventListener('mouseleave', onLeave);
    };
  }, []);

  const ensureLoop = useCallback(() => {
    if (rafRef.current) return;
    stateRef.current.lastFrameAt = performance.now();
    const tick = (now) => {
      const s = stateRef.current;
      const dt = Math.min(0.05, Math.max(0, (now - s.lastFrameAt) / 1000));
      s.lastFrameAt = now;

      if (s.reducedMotion) {
        s.angle = 0;
        s.eyeL = 0;
        s.eyeR = 0;
        s.pose.tx = 0;
        s.pose.ty = 0;
        s.pose.sq = 0;
        s.pose.tilt = 0;
        s.speed = 0;
        s.settling = false;
        applyAngle(0);
        rafRef.current = 0;
        return;
      }

      if (s.mode === 'rock') {
        s.settling = false;
        s.blinkStartAt = 0;
        if (!s.move) s.move = pickLoadingMove(null);
        s.move.t += dt;
        const target = s.move.t <= s.move.dur
          ? evalLoadingMove(s.move)
          : { tx: 0, ty: 0, sq: 0, tilt: 0, eyeL: 0, eyeR: 0 };
        if (s.move.t >= s.move.dur + s.move.pause) {
          s.move = pickLoadingMove(s.move.name);
        }
        const blend = Math.min(1, dt * 7);
        s.pose.tx += (target.tx - s.pose.tx) * blend;
        s.pose.ty += (target.ty - s.pose.ty) * blend;
        s.pose.sq += (target.sq - s.pose.sq) * blend;
        s.pose.tilt += (target.tilt - s.pose.tilt) * blend;
        const bodyTx = formatBodyTx(s.pose);
        const blinkK = Math.min(1, dt * 12);
        const p = pointerRef.current;
        const eyeKL = Math.min(1, dt * 6.0);
        const eyeKR = Math.min(1, dt * 4.8);
        // Each entry eases smoothly from its own live eye angles; tracks cursor while active.
        let firstL = 0;
        let firstR = 0;
        let first = true;
        for (const entry of nodesRef.current) {
          const curL = entry.curL ?? 0;
          const curR = entry.curR ?? 0;
          const gaze = cursorEyeTargets(entry, p, now);
          const wantL = gaze ? gaze.wantL : target.eyeL;
          const wantR = gaze ? gaze.wantR : target.eyeR;
          const nextL = curL + shortestDelta(curL, wantL) * (gaze ? eyeKL : blend);
          const nextR = curR + shortestDelta(curR, wantR) * (gaze ? eyeKR : blend);
          const nextBlink = relaxBlink(entry, 1, blinkK);
          applyEntry(entry, nextL, nextR, bodyTx, nextBlink);
          if (first) {
            firstL = nextL;
            firstR = nextR;
            first = false;
          }
        }
        s.eyeL = firstL;
        s.eyeR = firstR;
        s.angle = firstL;
        rafRef.current = requestAnimationFrame(tick);
        return;
      }

      // Smoothly return body pose to neutral (0,0,0,0) when leaving loading/breathing mode.
      const poseActive =
        Math.abs(s.pose.tx) > 0.02 ||
        Math.abs(s.pose.ty) > 0.02 ||
        Math.abs(s.pose.sq) > 0.002 ||
        Math.abs(s.pose.tilt) > 0.05;
      if (poseActive) {
        const relax = Math.min(1, dt * 8);
        s.pose.tx *= 1 - relax;
        s.pose.ty *= 1 - relax;
        s.pose.sq *= 1 - relax;
        s.pose.tilt *= 1 - relax;
      } else {
        s.pose.tx = 0;
        s.pose.ty = 0;
        s.pose.sq = 0;
        s.pose.tilt = 0;
      }
      const relaxBodyTx = poseActive ? formatBodyTx(s.pose) : '';

      if (s.mode === 'spin') {
        s.settling = false;
        s.move = null;
        s.blinkStartAt = 0;
        const speedBlend = Math.min(1, dt * (s.targetSpeed > s.speed ? 3.5 : 3.8));
        s.speed += (s.targetSpeed - s.speed) * speedBlend;
        const dStep = s.speed * dt;
        const blinkK = Math.min(1, dt * 10);
        const phaseK = Math.min(1, dt * 3.5);
        // Advance each eye STRICTLY forward from its exact live angle (e.g. cursor tracking)
        // and gently sync eyeR to eyeL without ever whipping backward toward 0°.
        let firstL = 0;
        let firstR = 0;
        let first = true;
        for (const entry of nodesRef.current) {
          const curL = entry.curL ?? s.angle;
          const curR = entry.curR ?? s.angle;
          const nextL = curL + dStep;
          // Gently close any phase gap between right and left eyes without reversing direction.
          const gap = shortestDelta(curR, curL);
          const pull = Math.max(-dStep * 0.45, Math.min(dStep * 0.45 + 60 * dt, gap * phaseK));
          const nextR = Math.abs(gap) < 0.4 ? nextL : curR + dStep + pull;
          const nextBlink = relaxBlink(entry, 1, blinkK);
          applyEntry(entry, nextL, nextR, relaxBodyTx, nextBlink);
          if (first) {
            firstL = nextL;
            firstR = nextR;
            first = false;
          }
        }
        s.angle = firstL;
        s.eyeL = firstL;
        s.eyeR = firstR;
        rafRef.current = requestAnimationFrame(tick);
        return;
      }

      // Idle: monotonic ease-out cleanly onto a multiple of 360° (canonical ↙ · · ↗), zero overshoot or reversal.
      const runAliveIdle = () => {
        s.idlePhase += dt;
        const breathSq = Math.sin(s.idlePhase * 1.2) * 0.014;
        // Smoothly blend breathing into s.pose so leaving loading/spin never jumps body scale.
        const pb = Math.min(1, dt * 6);
        s.pose.tx *= 1 - pb;
        s.pose.ty *= 1 - pb;
        s.pose.sq += (breathSq - s.pose.sq) * pb;
        s.pose.tilt *= 1 - pb;
        const bodyTx = formatBodyTx(s.pose);

        let blinkY = 1;
        if (s.blinkStartAt) {
          const bt = (now - s.blinkStartAt) / 170;
          if (bt >= 1) {
            s.blinkStartAt = 0;
            s.nextBlinkAt = now + 5000 + Math.random() * 5000;
          } else {
            blinkY = Math.max(0.07, 1 - Math.sin(bt * Math.PI) * 0.93);
          }
        } else if (now >= s.nextBlinkAt) {
          s.blinkStartAt = now;
        }

        const p = pointerRef.current;
        for (const entry of nodesRef.current) {
          const gaze = cursorEyeTargets(entry, p, now);
          const tracking = gaze !== null;
          const wantL = gaze ? gaze.wantL : 0;
          const wantR = gaze ? gaze.wantR : 0;
          const kL = Math.min(1, dt * (tracking ? 5.5 : 3.2));
          const kR = Math.min(1, dt * (tracking ? 4.2 : 2.8));
          const nextL = (entry.curL ?? 0) + shortestDelta(entry.curL ?? 0, wantL) * kL;
          const nextR = (entry.curR ?? 0) + shortestDelta(entry.curR ?? 0, wantR) * kR;
          const curL = !tracking && Math.abs(nextL) < 0.15 ? 0 : nextL;
          const curR = !tracking && Math.abs(nextR) < 0.15 ? 0 : nextR;
          applyEntry(entry, curL, curR, bodyTx, blinkY);
        }
        rafRef.current = requestAnimationFrame(tick);
      };

      // Check if any entry is still offset from canonical 0° / open eyelids (e.g. stopping from cursor tracking).
      const anyEntryOffset = () => {
        for (const entry of nodesRef.current) {
          if (Math.abs(shortestDelta(entry.curL ?? 0, 0)) > 0.25) return true;
          if (Math.abs(shortestDelta(entry.curR ?? 0, 0)) > 0.25) return true;
          if (Math.abs((entry.blinkY ?? 1) - 1) > 0.01) return true;
        }
        return false;
      };

      // When engine is NOT running (!s.alive), smoothly ease every entry from wherever it was back to 0°!
      if (!s.alive && !s.settling && Math.abs(s.speed) <= 90) {
        s.move = null;
        s.blinkStartAt = 0;
        if (anyEntryOffset() || poseActive) {
          const relaxK = Math.min(1, dt * 6);
          const blinkK = Math.min(1, dt * 12);
          for (const entry of nodesRef.current) {
            const curL = entry.curL ?? 0;
            const curR = entry.curR ?? 0;
            const nextL = curL + shortestDelta(curL, 0) * relaxK;
            const nextR = curR + shortestDelta(curR, 0) * relaxK;
            const nextBlink = relaxBlink(entry, 1, blinkK);
            applyEntry(
              entry,
              Math.abs(shortestDelta(nextL, 0)) < 0.25 ? 0 : nextL,
              Math.abs(shortestDelta(nextR, 0)) < 0.25 ? 0 : nextR,
              relaxBodyTx,
              nextBlink,
            );
          }
          s.angle = 0;
          s.eyeL = 0;
          s.eyeR = 0;
          s.speed = 0;
          rafRef.current = requestAnimationFrame(tick);
          return;
        }
        s.angle = 0;
        s.eyeL = 0;
        s.eyeR = 0;
        s.speed = 0;
        applyAngle(0);
        rafRef.current = 0;
        return;
      }

      if (!s.settling) {
        s.move = null;
        const modL = ((s.eyeL % 360) + 360) % 360;
        const modR = ((s.eyeR % 360) + 360) % 360;
        const distL = Math.min(modL, 360 - modL);
        const distR = Math.min(modR, 360 - modR);
        if (distL < 0.2 && distR < 0.2 && Math.abs(s.speed) < 2 && !poseActive) {
          s.angle = 0;
          s.eyeL = 0;
          s.eyeR = 0;
          s.speed = 0;
          if (!s.alive) {
            applyAngle(0);
            rafRef.current = 0;
            return;
          }
          runAliveIdle();
          return;
        }
        s.settling = true;
        s.settleStart = s.angle;
        s.settleStartAt = now;
        if (s.speed > 90) {
          const minDist = Math.max(40, s.speed * 0.28);
          s.settleTarget = Math.ceil((s.angle + minDist) / 360) * 360;
          const D = s.settleTarget - s.settleStart;
          s.settleDuration = Math.min(1.6, Math.max(0.35, (3 * D) / s.speed));
          s.settleKind = 'cubicOut';
        } else {
          s.settleTarget = Math.round(s.angle / 360) * 360;
          const D = Math.abs(s.settleTarget - s.settleStart);
          s.settleDuration = Math.min(0.8, Math.max(0.30, D / 160));
          s.settleKind = 'smoothstep';
        }
      }

      const elapsed = (now - s.settleStartAt) / 1000;
      const u = s.settleDuration > 0 ? Math.min(1, Math.max(0, elapsed / s.settleDuration)) : 1;
      if (u >= 1 && !poseActive) {
        s.angle = 0;
        s.eyeL = 0;
        s.eyeR = 0;
        s.speed = 0;
        s.settling = false;
        if (!s.alive) {
          applyAngle(0);
          rafRef.current = 0;
          return;
        }
        runAliveIdle();
        return;
      }

      const D = s.settleTarget - s.settleStart;
      if (u < 1) {
        if (s.settleKind === 'cubicOut') {
          const inv = 1 - u;
          s.angle = s.settleStart + D * (1 - inv * inv * inv);
          s.speed = (3 * D * inv * inv) / s.settleDuration;
        } else {
          const eased = u * u * (3 - 2 * u);
          s.angle = s.settleStart + D * eased;
          s.speed = (6 * D * u * (1 - u)) / s.settleDuration;
        }
      } else {
        s.angle = s.settleTarget;
        s.speed = 0;
      }
      s.eyeL = s.angle;
      s.eyeR += (s.angle - s.eyeR) * Math.min(1, dt * 11);
      if (Math.abs(s.angle - s.eyeR) < 0.25) s.eyeR = s.angle;
      const blinkK = Math.min(1, dt * 12);
      for (const entry of nodesRef.current) {
        const nextBlink = relaxBlink(entry, 1, blinkK);
        applyEntry(entry, s.eyeL, s.eyeR, relaxBodyTx, nextBlink);
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  }, [applyAngle, applyEntry]);

  useEffect(() => {
    stateRef.current.reducedMotion = reducedMotion;
    if (reducedMotion) {
      stateRef.current.angle = 0;
      stateRef.current.speed = 0;
      applyAngle(0);
    } else if (stateRef.current.mode !== 'idle') {
      ensureLoop();
    }
  }, [reducedMotion, applyAngle, ensureLoop]);

  // React to engine status & token counter deltas.
  useEffect(() => {
    const s = stateRef.current;
    const now = performance.now();
    const effective = offline ? 'offline' : status;

    if (effective === 'starting' || effective === 'stopping') {
      s.alive = false;
      s.mode = 'rock';
      s.targetSpeed = 0;
      s.lastTokens = null;
      setDisplayRate(0);
      if (!s.reducedMotion) ensureLoop();
      return;
    }

    if (effective !== 'running') {
      s.alive = false;
      s.mode = 'idle';
      s.targetSpeed = 0;
      s.lastTokens = null;
      s.lastSampleAt = 0;
      setDisplayRate(0);
      if (!s.reducedMotion) ensureLoop();
      return;
    }

    s.alive = true;

    const total = telemetry?.totalTokens;
    if (total == null) {
      // No counter yet (e.g. just finished loading): smoothly relax body & eyes back to ready ↙ · · ↗.
      s.mode = 'idle';
      s.targetSpeed = 0;
      setDisplayRate(0);
      if (!s.reducedMotion) ensureLoop();
      return;
    }

    if (s.lastTokens === null || total < s.lastTokens) {
      // First reading after start/reset: smoothly settle out of loading without a phantom jump.
      s.lastTokens = total;
      s.lastSampleAt = now;
      s.mode = 'idle';
      s.targetSpeed = 0;
      if (!s.reducedMotion) ensureLoop();
      return;
    }

    const deltaTokens = total - s.lastTokens;
    const dtSec = Math.max(0.25, (now - s.lastSampleAt) / 1000);
    s.lastTokens = total;
    s.lastSampleAt = now;

    if (deltaTokens > 0) {
      const instRate = deltaTokens / dtSec;
      s.lastTokenMoveAt = now;
      s.mode = 'spin';
      s.targetSpeed = visualDegPerSec(instRate);
      setDisplayRate(instRate);
      if (!s.reducedMotion) ensureLoop();
    } else {
      // Instant clean stop when decode counter stops moving.
      s.mode = 'idle';
      s.targetSpeed = 0;
      setDisplayRate(0);
      if (!s.reducedMotion) ensureLoop();
    }
  }, [status, offline, telemetry, ensureLoop]);

  useEffect(() => () => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = 0;
  }, []);

  const register = useCallback((entry) => {
    const s = stateRef.current;
    entry.curL = s.eyeL;
    entry.curR = s.eyeR;
    entry.blinkY = 1;
    nodesRef.current.add(entry);
    entry.left?.setAttribute('transform', `rotate(${entry.curL.toFixed(2)} 22.5 32)`);
    entry.right?.setAttribute('transform', `rotate(${entry.curR.toFixed(2)} 41.5 32)`);
    return () => {
      nodesRef.current.delete(entry);
    };
  }, []);

  const value = useMemo(
    () => ({ register, liveRate: displayRate, reducedMotion }),
    [register, displayRate, reducedMotion],
  );

  return <LafContext.Provider value={value}>{children}</LafContext.Provider>;
}

export function useLafInfo() {
  return useContext(LafContext);
}

/**
 * Official Laf mark (`pot1_derp_c`, diagonal ↙ · · ↗ pupils).
 * Variants:
 * - 'monolith': pastel pink monolith (#ee7798) with deep berry ink (#3f0e22)
 * - 'dark': dark surface (#18161c / #231920) with pink stroke & 1px gradient hairline
 * - 'bare': transparent background using `color` prop (or currentColor)
 */
export default function LafMark({
  size = 48,
  variant = 'monolith',
  color,
  strokeWidth,
  spin = true,
  onClick,
  sx,
  title,
}) {
  const ctx = useContext(LafContext);
  const svgRef = useRef(null);
  const bodyRef = useRef(null);
  const eyesRef = useRef(null);
  const leftRef = useRef(null);
  const rightRef = useRef(null);
  const gradId = useId();

  const register = ctx?.register;

  useEffect(() => {
    if (!spin || !register) return undefined;
    return register({
      svg: svgRef.current,
      body: bodyRef.current,
      eyes: eyesRef.current,
      left: leftRef.current,
      right: rightRef.current,
      curL: 0,
      curR: 0,
      blinkY: 1,
    });
  }, [spin, register]);

  const sw = strokeWidth ?? (size <= 24 ? 3.4 : size <= 40 ? 2.9 : 2.6);
  const pr = size <= 24 ? 2.3 : 1.9;
  const radius = Math.round(size / 3);
  const rate = ctx?.liveRate ?? 0;
  const autoTitle =
    title ??
    (spin && rate > 0.1 ? `Laf · 10 tokens = 1 full spin · ${rate.toFixed(1)} tok/s` : undefined);

  const svg = (
    <Box
      component="svg"
      ref={svgRef}
      viewBox="4 12 56 50"
      aria-hidden={onClick ? undefined : true}
      data-laf-rate={rate.toFixed(1)}
      sx={{
        display: 'block',
        overflow: 'visible',
        width: variant === 'bare' ? size : Math.round(size * 0.78),
        height: variant === 'bare' ? size : Math.round(size * 0.78),
        color:
          color ??
          (variant === 'monolith'
            ? 'md.monolithHeroInk'
            : variant === 'dark'
              ? 'md.primary'
              : 'md.primary'),
      }}
    >
      <g
        ref={bodyRef}
        fill="none"
        stroke="currentColor"
        strokeWidth={sw}
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M13 18 L20 22 Q32 18 44 22 L51 18" />
        <path d="M13 18 C5 27 5 49 20 53 L44 53 C59 49 59 27 51 18" />
        <g ref={eyesRef}>
          <circle cx="22.5" cy="32" r="8.2" />
          <circle cx="41.5" cy="32" r="8.2" />
          <g ref={leftRef}>
            <circle cx="18.2" cy="35.4" r={pr} fill="currentColor" stroke="none" />
          </g>
          <g ref={rightRef}>
            <circle cx="45.8" cy="28.6" r={pr} fill="currentColor" stroke="none" />
          </g>
        </g>
        <path d="M30 39 L32 42.5 L34 39 Z" fill="currentColor" />
        <path d="M23 53 L23 57 M20.5 57 L25.5 57 M41 53 L41 57 M38.5 57 L43.5 57" />
      </g>
    </Box>
  );

  if (variant === 'bare') {
    return (
      <Box
        component="span"
        title={autoTitle}
        data-laf-grad={gradId}
        sx={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0, ...sx }}
      >
        {svg}
      </Box>
    );
  }

  const clickable = Boolean(onClick);

  return (
    <Box
      component={clickable ? 'button' : 'div'}
      type={clickable ? 'button' : undefined}
      aria-label={clickable ? (autoTitle || 'faf home') : undefined}
      title={autoTitle}
      onClick={clickable ? onClick : undefined}
      sx={(theme) => ({
        appearance: 'none',
        p: 0,
        m: 0,
        width: size,
        height: size,
        flexShrink: 0,
        display: 'grid',
        placeItems: 'center',
        borderRadius: `${radius}px`,
        cursor: clickable ? 'pointer' : 'default',
        position: 'relative',
        transition: 'transform 150ms, border-color 150ms',
        ...(variant === 'monolith'
          ? {
              border: 'none',
              bgcolor: theme.vars.palette.md.monolithHero,
            }
          : {
              background: `linear-gradient(135deg, ${theme.vars.palette.md.heroAmbient} 0%, ${theme.vars.palette.md.surfaceContainer} 100%) padding-box,
                           linear-gradient(135deg, ${mix(theme.vars.palette.md.primary, 45)} 0%, ${mix(theme.vars.palette.md.secondary, 25)} 60%, ${theme.vars.palette.md.outlineVariant} 100%) border-box`,
              border: '1px solid transparent',
            }),
        ...(clickable && {
          '&:hover': { filter: 'brightness(1.06)' },
          '&:active': { transform: 'scale(0.95)' },
          '&:focus-visible': { outline: `2px solid ${theme.vars.palette.md.primary}`, outlineOffset: 3 },
        }),
        ...sx,
      })}
    >
      {svg}
    </Box>
  );
}

/**
 * Shared, DOM-free view-model logic for the console's verdict/filter/cap
 * decisions, loaded by the HTMX frontend at /static-core/core.js.
 */
(function (global) {
  'use strict';

  // Must match gui.server.ATTACK_CONF_THRESHOLD.
  const ATTACK_CONF = 0.5;

  // Scan sub-types are indistinguishable at window scope, so only the family
  // is reported when a window verdict is untrusted.
  const SCAN_CLASSES = Object.freeze([
    'Port Scan', 'OS Scan', 'Vulnerability Scan', 'Ping Sweep', 'Host Discovery',
  ]);

  /** Dominant class in a count map; ties keep the first inserted max for stable display. */
  function dominantClass(counts) {
    let best = null, bestN = 0;
    if (!counts) return best;
    for (const k of Object.keys(counts)) {
      if (counts[k] > bestN) { best = k; bestN = counts[k]; }
    }
    return best;
  }

  /**
   * Label for an untrusted window verdict: a confident per-flow class wins so
   * the head agrees with the ATTACKS counter, and scan sub-types collapse to a
   * family label because the model cannot distinguish them reliably.
   */
  function groupVerdictDisplay(label, untrustedSuggestion, conf,
                               perFlowClass, perFlowConf) {
    const original = String(label == null ? '' : label);
    if (!untrustedSuggestion) {
      return { label: original, isFamily: false, hint: null };
    }
    const pct = (typeof conf === 'number' && isFinite(conf))
      ? ' at ' + Math.round(conf * 100) + '%' : '';
    const pf = String(perFlowClass == null ? '' : perFlowClass);
    const pfConfident = typeof perFlowConf === 'number'
      && isFinite(perFlowConf) && perFlowConf >= ATTACK_CONF;
    if (pfConfident && pf.toLowerCase() !== 'benign' && pf !== original) {
      return {
        label: pf,
        isFamily: false,
        hint: 'Window model said ' + original + pct + ', but the cohort\'s '
              + 'per-flow calls say ' + pf + '. The window verdict is not a '
              + 'trusted override, so the per-flow call is used.',
      };
    }
    if (SCAN_CLASSES.indexOf(original) !== -1) {
      return {
        label: 'Scan (subtype unconfirmed)',
        isFamily: true,
        hint: 'Scan family suggested' + pct + '. The model cannot reliably '
              + 'distinguish scan sub-types, so ' + original
              + ' is not reported as a confirmed attack.',
      };
    }
    return { label: original, isFamily: false, hint: null };
  }

  /** Resolve the group head's verdict with the same policy as the ATTACKS counter. */
  function groupEffectiveVerdict(grp, attackConf) {
    const v = grp && grp.verdict;
    if (!v) return null;
    const atkConf = typeof attackConf === 'number' ? attackConf : ATTACK_CONF;
    const corroborated = (grp.corr || 0) > 0;
    const conf = v.conf || 0;
    const pfConsensus = dominantClass(grp.pfClasses);
    const pfConf = (pfConsensus && grp.pfClasses && grp.pfClasses[pfConsensus]
      && grp.pfConfSum)
      ? (grp.pfConfSum[pfConsensus] || 0) / grp.pfClasses[pfConsensus]
      : null;
    const disp = groupVerdictDisplay(
      v.label, v.trusted === false && !corroborated, conf, pfConsensus, pfConf);
    const overridden = !disp.isFamily && disp.label !== v.label;
    const effConf = overridden && typeof pfConf === 'number' ? pfConf : conf;
    const effAtk = !disp.isFamily
      && String(disp.label).toLowerCase() !== 'benign';
    const confAtk = effAtk && effConf >= atkConf;
    const agree = overridden ? (grp.pfClasses[disp.label] || 0) : (grp.corr || 0);
    const alarm = !disp.isFamily && confAtk
      && (v.trusted !== false || corroborated || overridden);
    return {
      label: disp.label,
      conf: effConf,
      atk: effAtk,
      alarm: alarm,
      isFamily: !!disp.isFamily,
      hint: disp.hint,
      corroborated: corroborated,
      overridden: overridden,
      agree: agree,
      windowLabel: v.label,
    };
  }

  /** Whether a flow passes the feed/class filters (`clsFilter` may be "__all"). */
  function passesFilter(r, feedFilter, clsFilter) {
    if (feedFilter === 'attack' && !r.is_attack) return false;
    if (feedFilter === 'benign' && r.is_attack) return false;
    if (clsFilter !== '__all' && r.class !== clsFilter) return false;
    return true;
  }

  function attackTag(r) {
    if (!r) return false;
    const v2 = r.final_source && r.final_source !== 'per_flow';
    if (v2) {
      // A window/gate override leaves the card in per-flow scope.
      return !!(r.class && String(r.class).toLowerCase() !== 'benign')
        && (Number(r.conf) || 0) >= ATTACK_CONF;
    }
    if (r.is_confident_attack != null) return !!r.is_confident_attack;
    return !!r.is_attack && (Number(r.conf) || 0) >= ATTACK_CONF;
  }

  /** 0 means no cap; blank, invalid or negative values use the caller's fallback. */
  function parseFlowCap(value, fallback) {
    const n = parseInt(String(value == null ? '' : value).trim(), 10);
    if (Number.isNaN(n) || n < 0) return fallback == null ? 0 : fallback;
    return n;
  }

  /**
   * Strip a numeric :port without mangling IPv6, then reduce a dotted-quad to
   * its /24 prefix; return null for an ungroupable value.
   */
  function groupKeyForIp(ip, mode) {
    let s = String(ip == null ? '' : ip).trim();
    if (!s) return null;
    const lc = s.lastIndexOf(':');
    if (lc > 0 && /^\d+$/.test(s.slice(lc + 1))) s = s.slice(0, lc);
    const parts = s.split('.');
    if (parts.length === 4 && parts.every(p => /^\d+$/.test(p))) {
      return parts.slice(0, 3).join('.');
    }
    return s || null;
  }

  function bucketKey(card, mode) {
    if (mode !== 'src' && mode !== 'dst') return null;
    const ip = mode === 'src' ? card.ds : card.ds2;
    return groupKeyForIp(ip, mode);
  }

  function statsFromState(state) {
    const total = state.num_classified || 0;
    const confAtk = state.num_confident_attacks || 0;
    const rawAtk = state.num_attacks || 0;
    const benign = state.num_benign || 0;
    const rate = total ? ((confAtk / total) * 100).toFixed(1) + '%' : null;
    const lowGuesses = Math.max(0, rawAtk - confAtk);
    return { total, attacks: confAtk, benign, rate, openFlows: state.open_flows || 0,
             packets: state.packets || 0, lowGuesses };
  }

  function fmt(n) {
    if (n == null || n === '' || (typeof n === 'number' && !isFinite(n))) return '0';
    return Number(n).toLocaleString();
  }

  const AciCore = { ATTACK_CONF, SCAN_CLASSES, passesFilter, attackTag,
                    parseFlowCap, groupKeyForIp, bucketKey, dominantClass,
                    groupVerdictDisplay, groupEffectiveVerdict, statsFromState,
                    fmt };
  // Expose globally in browsers and via CommonJS for tooling/tests.
  global.AciCore = AciCore;
  if (typeof module !== 'undefined' && module.exports) module.exports = AciCore;

})(typeof window !== 'undefined' ? window : globalThis);

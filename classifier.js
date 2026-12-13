/* GestureType recognition core: feature extraction, rule baseline, k-NN, stabilizer, vocabulary.
   Works in the browser (window.GT) and in Node (module.exports) so it can be unit-tested. */
(function (root) {
  const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));

  // 21 MediaPipe landmarks -> 63-dim vector, wrist-centred and scaled by palm size (wrist->middle MCP)
  function features(lm) {
    const w = lm[0], s = d(lm[0], lm[9]) || 1e-6, out = [];
    for (const p of lm) out.push((p.x - w.x) / s, (p.y - w.y) / s, ((p.z || 0) - (w.z || 0)) / s);
    return out;
  }

  const TIPS = [[8, 6], [12, 10], [16, 14], [20, 18]]; // [tip, pip] for index..pinky
  function fingerStates(lm) {
    const w = lm[0], palm = d(lm[0], lm[9]) || 1e-6;
    const ratios = TIPS.map(([t, p]) => d(w, lm[t]) / d(w, lm[p]));
    return { ratios, f: ratios.map(r => r > 1.2), thumb: d(lm[4], lm[5]) > 0.7 * palm };
  }

  // DEMO BASELINE (rule-based, not trained): finger-count digits 0-5.
  function baseline(lm) {
    const { ratios, f, thumb } = fingerStates(lm);
    const pat = f.map(Number).join('');
    const map = { '0000': thumb ? null : '0', '1000': '1', '1100': '2', '1110': '3', '1111': thumb ? '5' : '4' };
    const label = map[pat];
    if (!label) return null;
    const margin = Math.min(...ratios.map(r => Math.abs(r - 1.2)));
    return { label, confidence: Math.min(0.95, 0.55 + margin), source: 'baseline' };
  }

  // Trained classifier: distance-weighted k-NN over user/dataset landmark vectors.
  class KNN {
    constructor(k = 5, maxDist = 1.4) { this.k = k; this.maxDist = maxDist; this.data = []; }
    load(samples) { this.data = samples.map(s => ({ label: s.label, v: s.vec })); return this; }
    predict(vec) {
      if (!this.data.length) return null;
      const sc = this.data.map(s => {
        let a = 0; for (let i = 0; i < vec.length; i++) { const x = s.v[i] - vec[i]; a += x * x; }
        return { l: s.label, dist: Math.sqrt(a) };
      }).sort((a, b) => a.dist - b.dist).slice(0, this.k);
      if (sc[0].dist > this.maxDist) return { label: null, confidence: 0, reason: 'unsupported' };
      const votes = {}; let tot = 0;
      for (const s of sc) { const w = 1 / (s.dist + 1e-3); votes[s.l] = (votes[s.l] || 0) + w; tot += w; }
      const [label, wt] = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
      const prox = Math.max(0, 1 - sc[0].dist / this.maxDist);
      return { label, confidence: (wt / tot) * (0.5 + 0.5 * prox), source: 'trained' };
    }
  }

  // Emits a label once it has been stable for `need` frames; re-arms after the hand leaves / changes.
  class Stabilizer {
    constructor(need = 12) { this.need = need; this.cur = null; this.n = 0; this.fired = null; }
    push(label) {
      if (label !== this.cur) { this.cur = label; this.n = 0; if (label === null) this.fired = null; }
      this.n++;
      if (label && this.n >= this.need && this.fired !== label) { this.fired = label; return label; }
      return null;
    }
  }

  const chars = s => s.split('').map(t => ({ t, m: 'Letter ' + t, kind: 'char' }));
  const VOCAB = {
    Alphabet: chars('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
    Numbers: chars('0123456789').map(o => ({ ...o, m: 'Digit ' + o.t })),
    Symbols: [['+', 'Addition'], ['−', 'Subtraction'], ['×', 'Multiplication'], ['÷', 'Division'], ['=', 'Equals']]
      .map(([t, m]) => ({ t, m: m + ' symbol', kind: 'char' })),
    Mathematics: [['Addition', 'Combining numbers to get a sum'], ['Subtraction', 'Taking one quantity from another'],
      ['Multiplication', 'Repeated addition'], ['Division', 'Splitting into equal parts'], ['Algebra', 'Maths with symbols for unknowns'],
      ['Equation', 'Statement that two expressions are equal'], ['Geometry', 'Study of shapes, sizes and space']],
    'Computer Science': [['Computer', 'Machine that processes data'], ['Programming', 'Writing instructions for computers'],
      ['Algorithm', 'Step-by-step procedure to solve a problem'], ['Database', 'Organised collection of data'],
      ['Artificial Intelligence', 'Machines performing tasks needing human intelligence'], ['Internet', 'Global network of networks'],
      ['Software', 'Programs that run on hardware'], ['Hardware', 'Physical parts of a computer']],
    Physics: [['Force', 'Push or pull on an object'], ['Energy', 'Capacity to do work'], ['Gravity', 'Attraction between masses'],
      ['Motion', 'Change of position over time'], ['Electricity', 'Flow of electric charge'], ['Magnetism', 'Force from magnets and moving charge']],
    Chemistry: [['Atom', 'Smallest unit of an element'], ['Molecule', 'Two or more bonded atoms'], ['Element', 'Substance of one atom type'],
      ['Reaction', 'Process that changes substances'], ['Oxygen', 'Element O, supports combustion'], ['Hydrogen', 'Element H, lightest element']],
  };
  for (const k of ['Mathematics', 'Computer Science', 'Physics', 'Chemistry'])
    VOCAB[k] = VOCAB[k].map(([t, m]) => ({ t, m, kind: 'word' }));
  const ALL = {};
  for (const [cat, items] of Object.entries(VOCAB)) for (const it of items) ALL[it.t] = { ...it, cat };
  const BASELINE_LABELS = ['0', '1', '2', '3', '4', '5'];

  function joinToken(text, tok) {
    const kind = (ALL[tok] || {}).kind;
    if (kind === 'word') return text + (text && !text.endsWith(' ') ? ' ' : '') + tok + ' ';
    return text + tok;
  }


  // ---- Speech -> sign support ----
  // Built-in finger-count poses (digits 0-5), same geometry the baseline recognises.
  function synthPose(n) {
    const pat = [[0,0,0,0],[1,0,0,0],[1,1,0,0],[1,1,1,0],[1,1,1,1],[1,1,1,1]][n], thumb = n === 5;
    const lm = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.9, z: 0 })), mx = [0.43, 0.5, 0.57, 0.64];
    pat.forEach((e, f) => { const x = mx[f], b = 5 + 4 * f;
      lm[b] = { x, y: 0.7, z: 0 }; lm[b + 1] = { x, y: e ? 0.63 : 0.65, z: 0 }; lm[b + 2] = { x, y: e ? 0.54 : 0.7, z: 0 }; lm[b + 3] = { x, y: e ? 0.45 : 0.72, z: 0 }; });
    lm[1] = { x: 0.45, y: 0.85, z: 0 }; lm[2] = { x: 0.4, y: 0.82, z: 0 }; lm[3] = { x: thumb ? 0.34 : 0.44, y: thumb ? 0.8 : 0.78, z: 0 };
    lm[4] = thumb ? { x: 0.28, y: 0.78, z: 0 } : { x: 0.45, y: 0.75, z: 0 };
    return features(lm);
  }
  // label -> mean 63-D vector from recorded samples; recorded poses override built-ins.
  function buildPoses(samples) {
    const poses = {}; BASELINE_LABELS.forEach(l => { poses[l] = synthPose(+l); });
    const acc = {};
    for (const s of samples) { const a = acc[s.label] = acc[s.label] || { n: 0, v: new Array(63).fill(0) }; a.n++; for (let i = 0; i < 63; i++) a.v[i] += s.vec[i]; }
    for (const [l, a] of Object.entries(acc)) poses[l] = a.v.map(x => x / a.n);
    return poses;
  }
  const STOP = new Set(['a', 'an', 'the', 'is', 'are', 'am', 'of', 'to', 'and', 'it', 'this', 'that', 'be', 'in', 'on', 'at', 'so', 'um', 'uh']);
  const SPOKEN = { plus: '+', minus: '−', times: '×', multiplied: '×', divided: '÷', equals: '=', equal: '=' };
  const NUMW = { zero: '0', one: '1', two: '2', three: '3', four: '4', five: '5', six: '6', seven: '7', eight: '8', nine: '9' };
  const LOWER = {}; for (const k of Object.keys(ALL)) if (ALL[k].kind === 'word') LOWER[k.toLowerCase()] = k;
  // Text -> sign tokens: STEM words (incl. 2-3 word terms) as words, numbers/operators as symbols, other words fingerspelled.
  function tokenize(text) {
    const w = text.toLowerCase().replace(/[^a-z0-9+\-−×÷=\s]/g, ' ').split(/\s+/).filter(Boolean), out = [];
    for (let i = 0; i < w.length;) {
      let hit = null;
      for (let n = 3; n >= 1 && !hit; n--) { const k = w.slice(i, i + n).join(' '); if (LOWER[k]) { hit = [LOWER[k], n]; } }
      if (hit) { out.push({ t: hit[0], kind: 'word' }); i += hit[1]; continue; }
      const x = w[i++];
      if (x === 'by' && out.length && ['×', '÷'].includes(out[out.length - 1].t)) continue; // "multiplied by", "divided by"
      if (x === 'divided' ) { out.push({ t: '÷', kind: 'char' }); continue; }
      if (SPOKEN[x]) { out.push({ t: SPOKEN[x], kind: 'char' }); continue; }
      if (NUMW[x]) { out.push({ t: NUMW[x], kind: 'char' }); continue; }
      if (STOP.has(x)) continue;
      for (const c of x) { if (/[0-9]/.test(c)) out.push({ t: c, kind: 'char' }); else if (/[a-z]/.test(c)) out.push({ t: c.toUpperCase(), kind: 'char', spelled: true }); else if ('+−×÷='.includes(c)) out.push({ t: c, kind: 'char' }); }
    }
    return out;
  }

  const GT = { synthPose, buildPoses, tokenize, features, fingerStates, baseline, KNN, Stabilizer, VOCAB, ALL, BASELINE_LABELS, joinToken };
  if (typeof module !== 'undefined' && module.exports) module.exports = GT; else root.GT = GT;
})(typeof window !== 'undefined' ? window : globalThis);

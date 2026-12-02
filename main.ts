// Nonogram solver — written fresh for make.fun's "Build the best nonogram solver,
// 2 December 2026" bounty (program/v1, Node 22, plain JavaScript in main.ts).
//
// Method (own design, no copied solver):
//   1. Exact line solving: for every row/column, a forward/backward DP over the
//      block clues finds the cells every consistent placement agrees on.
//   2. Belief propagation: each line's posterior marginals come from a
//      weighted forward/backward DP over its placements; row and column
//      marginals combine (odds product, damped) over fixed sweeps. Random
//      dense puzzles leave ~99% of cells unknown to line solving alone, so
//      propagation without beliefs cannot crack them.
//   3. Decimation + depth-first search: the most certain cells are fixed in
//      batches, propagation repeats, then the search branches on the most
//      certain remaining cell, likelier value first. Three attempts share one
//      work budget: two decimation attempts first (they fail fast on
//      contradiction, ~3k work), then pure BP-guided branching with the bulk.
//      Deep nodes use a single BP sweep (warm-started messages), which proved
//      both cheaper and better-guided than several sweeps.
//   4. Deterministic work budgets only: every line solve and every BP sweep
//      costs work units against a per-puzzle budget. No wall clock is ever
//      read, so two runs on the same set produce byte-identical output.
//   5. A puzzle whose budget runs out is still answered in the stated format
//      (unknown cells written as '.'), so the entry always passes format.
//
// Run locally on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
// The grader runs: node /bot/main.ts  (reads /input, writes /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const { width, height } = puzzle;
  const out = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Exact line solver (forward/backward DP over block placements).
//
// A scratch object holds reusable buffers sized for the puzzle's longest line
// and longest clue, so solving a line allocates nothing.
// ---------------------------------------------------------------------------

class LineSolver {
  constructor(maxLen, maxClue) {
    const W = maxLen + 1;
    this.W = W;
    this.fwd = new Uint8Array((maxClue + 1) * W);
    this.bwd = new Uint8Array((maxClue + 1) * W);
    this.cnt = new Uint32Array((maxClue + 1) * W);
    this.emptyPref = new Int32Array(maxLen + 1);
    this.filledPref = new Int32Array(maxLen + 1);
    this.diff = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.lineBuf = new Int8Array(maxLen);
    this.outBuf = new Int8Array(maxLen);
    // Weighted-DP scratch for line marginals (belief propagation).
    this.fwdF = new Float64Array((maxClue + 1) * (maxLen + 1));
    this.bwdF = new Float64Array((maxClue + 1) * (maxLen + 1));
    this.pfF = new Float64Array(maxLen + 1);
    this.pfE = new Float64Array(maxLen + 1);
    this.zfF = new Int32Array(maxLen + 1);
    this.zfE = new Int32Array(maxLen + 1);
    this.diffF = new Float64Array(maxLen + 1);
  }

  // Solve one line exactly. `line` holds 0/1/2 per cell, `clue` the block
  // lengths, `out` receives the forced cells (0 where still undecided).
  // Returns false on contradiction.
  solve(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const W = this.W;
    const { fwd, bwd, emptyPref, filledPref, diff, canEmpty } = this;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;

    // fwd[j*W+i]: first j blocks fit in [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W + L] !== 1) return false;

    // bwd[j*W+i]: blocks j..k-1 fit in [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    // canEmpty[c]: some placement leaves cell c empty.
    for (let c = 0; c < L; c++) {
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) { e = 1; break; }
      }
      canEmpty[c] = e;
    }

    // Fill coverage: every valid (block, start) placement marks its span.
    for (let i = 0; i <= L; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (!right) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      const covered = run > 0;
      const emptyOk = canEmpty[c] === 1;
      if (!covered && !emptyOk) return false;
      if (line[c] === FILLED && !covered) return false;
      if (line[c] === EMPTY && !emptyOk) return false;
      out[c] = !emptyOk ? FILLED : !covered ? EMPTY : UNKNOWN;
      if (line[c] !== UNKNOWN) out[c] = line[c];
    }
    return true;
  }

  // Number of placements of `line` against `clue`, capped at cap+1.

  // Enumerate placements of `line` against `clue` (at most `limit` of them).
  // Each placement is returned as an Int8Array of 0/1/2 (UNKNOWN cells that
  // stay undecided are left UNKNOWN... in practice every cell of a placed
  // line is decided: filled inside blocks, empty outside).
  // Uses the fwd/bwd tables from the most recent solve() call on this line,
  // so call solve() first (it returns true exactly when placements exist).

  // Posterior marginals of one line under per-cell priors: `prior[c]` is the
  // current belief that cell c is filled (0/1 for decided cells). `out[c]`
  // receives P(cell c filled | clue), over placements weighted by the priors.
  // Returns false when no placement is consistent with the priors
  // (a contradiction). Weighted forward/backward DP over block placements.
  marginals(line, clue, prior, out) {
    const L = line.length;
    const k = clue.length;
    const W = this.W;
    const { fwdF, bwdF, pfF, pfE, zfF, zfE, diffF } = this;
    // Per-cell weights: wF[c] = prior (filled), wE[c] = 1 - prior (empty).
    // Prefix products with zero counts, so a product over [a, b) is O(1).
    pfF[0] = 1; zfF[0] = 0;
    pfE[0] = 1; zfE[0] = 0;
    for (let c = 0; c < L; c++) {
      const wf = prior[c];
      const we = 1 - prior[c];
      pfF[c + 1] = pfF[c] * (wf === 0 ? 1 : wf);
      zfF[c + 1] = zfF[c] + (wf === 0 ? 1 : 0);
      pfE[c + 1] = pfE[c] * (we === 0 ? 1 : we);
      zfE[c + 1] = zfE[c] + (we === 0 ? 1 : 0);
    }
    const prodF = (a, b) => (zfF[b] - zfF[a] > 0 ? 0 : pfF[b] / pfF[a]);
    const prodE = (a, b) => (zfE[b] - zfE[a] > 0 ? 0 : pfE[b] / pfE[a]);
    const wE = (c) => 1 - prior[c];

    // fwdF[j*W+i]: total weight of placing the first j blocks in [0, i).
    for (let i = 0; i <= L; i++) fwdF[i] = prodE(0, i);
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      fwdF[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = fwdF[base + i - 1] * wE(i - 1);
        const s = i - len;
        if (s >= 0) {
          const prefix = j === 1 ? fwdF[s] : s >= 1 ? fwdF[prev + s - 1] * wE(s - 1) : 0;
          v += prefix * prodF(s, i);
        }
        fwdF[base + i] = v;
      }
    }
    const total = fwdF[k * W + L];
    if (!(total > 0)) return false;

    // bwdF[j*W+i]: total weight of placing blocks j..k-1 in [i, L).
    for (let i = 0; i <= L; i++) bwdF[k * W + i] = prodE(i, L);
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      bwdF[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = bwdF[base + i + 1] * wE(i);
        const e = i + len;
        if (e <= L) {
          const suffix = j === k - 1 ? bwdF[k * W + e] : e < L ? bwdF[next + e + 1] * wE(e) : 0;
          v += prodF(i, e) * suffix;
        }
        bwdF[base + i] = v;
      }
    }

    // Filled mass per cell: sum over (block, start) covering it, via a
    // difference array, then P(filled) = mass / total.
    for (let i = 0; i <= L; i++) diffF[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        const left = j === 0 ? fwdF[s] : s >= 1 ? fwdF[j * W + s - 1] * wE(s - 1) : 0;
        if (left === 0) continue;
        const right = j === k - 1 ? bwdF[k * W + e] : e < L ? bwdF[(j + 1) * W + e + 1] * wE(e) : 0;
        if (right === 0) continue;
        const m = left * prodF(s, e) * right;
        if (m === 0) continue;
        diffF[s] += m;
        diffF[e] -= m;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diffF[c];
      let q = run / total;
      if (q < 0) q = 0;
      else if (q > 1) q = 1;
      out[c] = q;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Propagation + search. One Solver owns a puzzle, its grid and its budget.
// ---------------------------------------------------------------------------


class Solver {
  constructor(puzzle, budget) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.grid = new Int8Array(this.W * this.H); // all UNKNOWN
    this.budget = budget;
    this.work = 0; // line solves + placement counts spent
    this.limit = budget; // work ceiling of the current attempt (<= budget)
    this.outOfBudget = false;
    let maxLen = Math.max(this.W, this.H);
    let maxClue = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxClue = Math.max(maxClue, c.length);
    this.ls = new LineSolver(maxLen, maxClue);
    // Belief-propagation scratch: cavity messages (row-side and column-side
    // marginals, each excluding the other side's evidence) plus the combined
    // beliefs. Messages persist across calls inside one attempt (warm start).
    this.rMsg = new Float64Array(this.W * this.H);
    this.cMsg = new Float64Array(this.W * this.H);
    this.priorBuf = new Float64Array(maxLen);
    this.margBuf = new Float64Array(maxLen);
    this.cfg = { thresh: 0.98, batch: 25, sweeps0: 8, sweeps: 3 };
  }

  // Propagate to a fixed point over the dirty lines only. `rowDirty` /
  // `colDirty` are consumed (cleared as lines are solved) and extended as
  // cells change. Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, rowDirty, colDirty) {
    const { p, W, H, ls } = this;
    const lb = ls.lineBuf;
    const ob = ls.outBuf;
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          lb[x] = grid[y * W + x];
          if (lb[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.limit) { this.outOfBudget = true; return 'budget'; }
        if (!ls.solve(lb.subarray(0, W), p.rows[y], ob.subarray(0, W))) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (ob[x] !== lb[x]) {
            grid[y * W + x] = ob[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          lb[y] = grid[y * W + x];
          if (lb[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.limit) { this.outOfBudget = true; return 'budget'; }
        if (!ls.solve(lb.subarray(0, H), p.cols[x], ob.subarray(0, H))) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (ob[y] !== lb[y]) {
            grid[y * W + x] = ob[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  // Fresh all-dirty sets.
  allDirty() {
    return [new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1)];
  }

  // Dirty sets for "one row changed" / "one column changed".
  cellDirtySet(cell) {
    const rd = new Uint8Array(this.H);
    const cd = new Uint8Array(this.W);
    rd[(cell / this.W) | 0] = 1;
    cd[cell % this.W] = 1;
    return [rd, cd];
  }

  dirtyFromCells(cells) {
    const rd = new Uint8Array(this.H);
    const cd = new Uint8Array(this.W);
    for (const cell of cells) {
      rd[(cell / this.W) | 0] = 1;
      cd[cell % this.W] = 1;
    }
    return [rd, cd];
  }

  // -------------------------------------------------------------------------
  // Belief propagation with cavity messages. `rMsg` holds each cell's
  // row-side marginal (computed from the column messages as priors) and
  // `cMsg` the column-side marginal (from the row messages), so neither side
  // counts the other's evidence twice. Messages persist across calls (warm
  // start) and are reset to 0.5 at the start of each attempt. `beliefs` is
  // filled with the combined marginal per cell (odds product of the two
  // sides). Fixed sweep counts only, so the result is deterministic.
  // Returns beliefs, or null when some line has no placement consistent
  // with the priors (a contradiction).
  // -------------------------------------------------------------------------
  runBP(grid, beliefs, sweeps) {
    const { p, W, H, ls } = this;
    const { rMsg, cMsg, priorBuf, margBuf } = this;
    const lb = ls.lineBuf;
    const clampP = (v) => (v < 1e-3 ? 1e-3 : v > 1 - 1e-3 ? 1 - 1e-3 : v);
    for (let s = 0; s < sweeps; s++) {
      if (this.work + (W + H) > this.limit) { this.outOfBudget = true; return null; }
      this.work += W + H;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          lb[x] = grid[y * W + x];
          priorBuf[x] = grid[y * W + x] === FILLED ? 1 : grid[y * W + x] === EMPTY ? 0 : clampP(cMsg[y * W + x]);
        }
        if (!ls.marginals(lb.subarray(0, W), p.rows[y], priorBuf.subarray(0, W), margBuf.subarray(0, W))) return null;
        for (let x = 0; x < W; x++) rMsg[y * W + x] = 0.5 * rMsg[y * W + x] + 0.5 * margBuf[x];
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          lb[y] = grid[y * W + x];
          priorBuf[y] = grid[y * W + x] === FILLED ? 1 : grid[y * W + x] === EMPTY ? 0 : clampP(rMsg[y * W + x]);
        }
        if (!ls.marginals(lb.subarray(0, H), p.cols[x], priorBuf.subarray(0, H), margBuf.subarray(0, H))) return null;
        for (let y = 0; y < H; y++) cMsg[y * W + x] = 0.5 * cMsg[y * W + x] + 0.5 * margBuf[y];
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === FILLED) { beliefs[i] = 1; continue; }
      if (grid[i] === EMPTY) { beliefs[i] = 0; continue; }
      let r = rMsg[i];
      let c = cMsg[i];
      if (r < 1e-6) r = 1e-6; else if (r > 1 - 1e-6) r = 1 - 1e-6;
      if (c < 1e-6) c = 1e-6; else if (c > 1 - 1e-6) c = 1 - 1e-6;
      const o = (r / (1 - r)) * (c / (1 - c));
      beliefs[i] = o / (1 + o);
    }
    return beliefs;
  }

  // Unknown cells whose belief is beyond the decimation threshold, most
  // certain first, at most cfg.batch of them.
  pickDecimate(grid, beliefs) {
    const { thresh, batch } = this.cfg;
    if (batch <= 0) return [];
    const cands = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = beliefs[i];
      if (b >= thresh || b <= 1 - thresh) cands.push(i);
    }
    cands.sort((a, b) => Math.abs(beliefs[b] - 0.5) - Math.abs(beliefs[a] - 0.5));
    return cands.slice(0, batch);
  }

  verify(grid) {
    const { p, W, H } = this;
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells) => {
      const out = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = [];
      for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
      if (!same(clueOf(col), p.cols[x])) return false;
    }
    return true;
  }

  // The unknown cell count of a line, and its first unknown cell.

  // Read one line's cells into the shared line buffer.

  // The most constrained line: among the few lines with the fewest unknown
  // cells, the one with the fewest placements. Returns {isRow, idx, count}
  // or null when the budget ran out.

  // Trial propagation on the most constrained line: try every placement,
  // propagate each, and set the cells every surviving placement agrees on.
  // Returns {st, cells}: st 'solved' | 'contradiction' | 'budget' |
  // 'progress' | 'none'; cells the changed cell indices on 'progress'.

  // Pick the branch: the most constrained line's placements, or a single
  // cell of that line when it still has many placements.

  // Depth-first search from `grid` with its dirty sets and beliefs.
  // At each node: exact propagation, then belief propagation + decimation
  // rounds (fix the most certain cells in batches), then branch on the most
  // certain remaining cell, likelier value first. Returns a solved grid,
  // or null.
  dfs(grid, rowDirty, colDirty, beliefs, depth) {
    if (this.outOfBudget) return null;
    let status = this.propagate(grid, rowDirty, colDirty);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const cfg = this.cfg;
    for (let round = 0; round < 40; round++) {
      if (this.outOfBudget) return null;
      const bp = this.runBP(grid, beliefs, depth === 0 && round === 0 ? cfg.sweeps0 : cfg.sweeps);
      if (!bp) return null;
      const batch = this.pickDecimate(grid, beliefs);
      if (batch.length === 0) break;
      for (const cell of batch) grid[cell] = beliefs[cell] >= 0.5 ? FILLED : EMPTY;
      const [rd, cd] = this.dirtyFromCells(batch);
      status = this.propagate(grid, rd, cd);
      if (status === 'solved') return grid;
      if (status !== 'stuck') return null;
    }
    // Branch on the most-certain remaining unknown cell.
    let cell = -1;
    let bestCert = -1;
    let bestVal = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const cert = Math.abs(beliefs[i] - 0.5);
      if (cert > bestCert) {
        bestCert = cert;
        cell = i;
        bestVal = beliefs[i] >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (cell < 0) return null;
    for (const v of [bestVal, bestVal === FILLED ? EMPTY : FILLED]) {
      if (this.outOfBudget) return null;
      const g = grid.slice();
      g[cell] = v;
      const nb = beliefs.slice();
      nb[cell] = v === FILLED ? 1 : 0;
      const [rd, cd] = this.cellDirtySet(cell);
      const r = this.dfs(g, rd, cd, nb, depth + 1);
      if (r) return r;
    }
    return null;
  }

  solve() {
    if (process.env.NONO_DEBUG) {
      const g = this.grid.slice();
      const [rd, cd] = this.allDirty();
      const st = this.propagate(g, rd, cd);
      let unk = 0;
      for (const c of g) if (c === UNKNOWN) unk++;
      console.error(`  [debug] after line-solve: status=${st} unknown=${unk}/${g.length} work=${this.work}`);
      this.work = 0;
      this.outOfBudget = false;
    }
    // Attempts share one work budget: aggressive decimation first, then
    // stricter decimation, then pure BP-guided branching (no decimation).
    // A failed attempt that ends in contradiction (not budget) retries
    // stricter; a budget exhaustion stops all attempts.
    const attempts = [
      { thresh: 0.98, batch: 25, sweeps0: 8, sweeps: 1, share: 0.15 },
      { thresh: 0.99, batch: 10, sweeps0: 8, sweeps: 1, share: 0.30 },
      { thresh: 1.0, batch: 0, sweeps0: 8, sweeps: 1, share: 1.0 },
    ];
    for (const cfg of attempts) {
      this.cfg = cfg;
      this.outOfBudget = false;
      this.limit = Math.min(this.budget, Math.floor(cfg.share * this.budget));
      this.rMsg.fill(0.5);
      this.cMsg.fill(0.5);
      const grid = new Int8Array(this.W * this.H);
      const beliefs = new Float64Array(this.W * this.H).fill(0.5);
      const [rd, cd] = this.allDirty();
      const r = this.dfs(grid, rd, cd, beliefs, 0);
      if (r) {
        this.grid.set(r);
        return this.grid;
      }
      // Continue to the next attempt unless the whole puzzle budget is
      // spent (hitting one attempt's share just moves on to the next).
      if (this.work >= this.budget) break;
    }
    return this.grid; // unsolved: partial grid (unknowns print as '.')
  }
}

// ---------------------------------------------------------------------------
// Budget allocation: one deterministic work budget per puzzle, by size tier.
// Calibrated so a full 10-puzzle set runs well inside the 60 s wall on the
// grader's 1-CPU sandbox (see work notes in the repo README).
// ---------------------------------------------------------------------------

function budgetFor(puzzle) {
  const side = Math.max(puzzle.width, puzzle.height);
  if (side <= 30) return 25000;
  if (side <= 50) return 120000;
  return 60000;
}

// ---------------------------------------------------------------------------
// Driver: /input/<id>/puzzle.txt -> /output/<id>/solution.txt
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

export { LineSolver, Solver, parsePuzzle, gridText };

for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const solver = new Solver(puzzle, budgetFor(puzzle));
  const t0 = process.env.NONO_DEBUG ? Date.now() : 0;
  const grid = solver.solve();
  if (process.env.NONO_DEBUG) {
    const solved = solver.verify(grid);
    console.error(`${id} ${puzzle.width}x${puzzle.height} solved=${solved} work=${solver.work} budget=${solver.budget} oob=${solver.outOfBudget} ms=${Date.now() - t0}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}

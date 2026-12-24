//! The primitives both networks are built from.
//!
//! The code is compiled once per instruction set ([`Isa`]) and picked at run
//! time. Every sum has a fixed order and nothing is fused into FMA, so the
//! numbers are identical to the bit whichever copy runs.
//!
//! The matrix kernel is its own function in each copy, never inlined into the
//! forward pass around it: in a function that large the compiler stops keeping
//! the accumulators in registers. Everything else is `#[inline(always)]`, to be
//! vectorised for the copy it lands in.

/// The instruction sets the code is compiled for, worst first.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Isa {
    Baseline,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Isa {
    /// The ones this CPU runs. Nothing else may make a value of this type: the
    /// calls into the compiled copies rely on it.
    pub fn available() -> impl DoubleEndedIterator<Item = Isa> {
        [
            Some(Isa::Baseline),
            #[cfg(target_arch = "x86_64")]
            std::arch::is_x86_feature_detected!("avx2").then_some(Isa::Avx2),
            #[cfg(target_arch = "x86_64")]
            std::arch::is_x86_feature_detected!("avx512f").then_some(Isa::Avx512),
        ]
        .into_iter()
        .flatten()
    }

    pub fn detect() -> Isa {
        Isa::available().next_back().unwrap_or(Isa::Baseline)
    }
}

/// How many rows, or panels of a lone row, one pass over the weights covers
/// without AVX: x86-64 has 16 SIMD registers to hold their accumulators and
/// weights, AArch64 has 32.
const BASELINE_TILE: usize = if cfg!(target_arch = "aarch64") { 4 } else { 2 };

/// Outputs computed side by side: one AVX-512 register, two AVX2 ones.
pub(crate) const LANES: usize = 16;

/// [`LANES`] consecutive outputs.
pub(crate) type Panel = [f32; LANES];

/// The most rows or panels a tile holds.
const MAX_TILE: usize = 8;

/// `body` for every `i < n`, written out rather than looped: `n` is a constant,
/// so each copy indexes the accumulators by a constant too. Left to unroll a
/// loop, the compiler sometimes does not, and then they stay in memory.
macro_rules! unrolled {
    ($i:ident < $n:ident => $body:block) => {
        unrolled!(@ $i $n $body 0 1 2 3 4 5 6 7)
    };
    (@ $i:ident $n:ident $body:block $($at:literal)*) => {
        const { assert!($n <= MAX_TILE) };
        $(if $at < $n {
            let $i: usize = $at;
            $body
        })*
    };
}

/// A layer's bias, padded to whole panels, and how many of the layer's last
/// inputs have been folded into it.
#[derive(Default)]
pub(crate) struct Bias {
    panels: Vec<Panel>,
    folded: usize,
}

/// Sequential reader over the payload, in `FORMAT.md` tensor order.
pub(crate) struct Params<'a>(pub &'a [f32]);

impl<'a> Params<'a> {
    fn take(&mut self, n: usize) -> &'a [f32] {
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        head
    }

    pub fn linear(&mut self, n_in: usize, n_out: usize) -> Linear {
        let torch = self.take(n_in * n_out);
        let bias = self.take(n_out);
        let panels = n_out.div_ceil(LANES);
        let mut w = vec![[0.0; LANES]; panels * n_in];
        let mut b = vec![[0.0; LANES]; panels];
        for o in 0..n_out {
            let (p, l) = (o / LANES, o % LANES);
            b[p][l] = bias[o];
            for i in 0..n_in {
                w[p * n_in + i][l] = torch[o * n_in + i];
            }
        }
        Linear {
            n_in,
            n_out,
            w,
            b: Bias {
                panels: b,
                folded: 0,
            },
        }
    }

    pub fn layer_norm(&mut self, d: usize) -> LayerNorm {
        LayerNorm {
            w: self.take(d).to_vec(),
            b: self.take(d).to_vec(),
        }
    }
}

pub(crate) struct Linear {
    n_in: usize,
    n_out: usize,
    /// `[panel][input][LANES]`, the last panel padded with zeros: the inner
    /// loop reads it front to back.
    w: Vec<Panel>,
    b: Bias,
}

/// The inputs of one call: the parts of a row are concatenated, and every part
/// holds all the rows, row-major.
struct Inputs<'a> {
    parts: &'a [&'a [f32]],
    rows: usize,
    /// The input column the first part starts at.
    first_column: usize,
}

impl Linear {
    #[inline(always)]
    pub fn bias(&self) -> &Bias {
        &self.b
    }

    /// `out[r] = bias + W[..k] · concat(parts)[r]`, for every row `r`.
    ///
    /// The number of rows is `out.len() / n_out`. `k`, the width of the
    /// concatenation, is what `bias` leaves: see [`Linear::fold`].
    pub fn forward(&self, isa: Isa, parts: &[&[f32]], bias: &Bias, out: &mut [f32]) {
        let inputs = Inputs {
            parts,
            rows: out.len() / self.n_out,
            first_column: 0,
        };
        debug_assert_eq!(
            parts.iter().map(|p| p.len() / inputs.rows).sum::<usize>() + bias.folded,
            self.n_in,
            "input width"
        );
        self.matrix_for(isa, &inputs, &bias.panels, out, self.n_out);
    }

    /// `out = bias + W[n_in - tail.len()..] · tail`: the share of an input that
    /// every row has in common, computed once and handed to
    /// [`Linear::forward`] as the bias.
    pub fn fold(&self, isa: Isa, tail: &[f32], out: &mut Bias) {
        out.panels.resize(self.b.panels.len(), [0.0; LANES]);
        out.folded = tail.len();
        let inputs = Inputs {
            parts: &[tail],
            rows: 1,
            first_column: self.n_in - tail.len(),
        };
        let stride = self.b.panels.len() * LANES;
        let flat = out.panels.as_flattened_mut();
        self.matrix_for(isa, &inputs, &self.b.panels, flat, stride);
    }

    /// [`Linear::matrix`], compiled for `isa`.
    fn matrix_for(
        &self,
        isa: Isa,
        inputs: &Inputs,
        bias: &[Panel],
        out: &mut [f32],
        stride: usize,
    ) {
        match isa {
            Isa::Baseline => self.matrix_baseline(inputs, bias, out, stride),
            // SAFETY: `Isa::available` asked the CPU before handing these out.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { self.matrix_avx2(inputs, bias, out, stride) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => unsafe { self.matrix_avx512(inputs, bias, out, stride) },
        }
    }

    #[inline(never)]
    fn matrix_baseline(&self, inputs: &Inputs, bias: &[Panel], out: &mut [f32], stride: usize) {
        self.matrix::<BASELINE_TILE, BASELINE_TILE>(inputs, bias, out, stride);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn matrix_avx2(&self, inputs: &Inputs, bias: &[Panel], out: &mut [f32], stride: usize) {
        self.matrix::<4, 4>(inputs, bias, out, stride);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    fn matrix_avx512(&self, inputs: &Inputs, bias: &[Panel], out: &mut [f32], stride: usize) {
        self.matrix::<8, 8>(inputs, bias, out, stride);
    }

    /// The kernel: `R` rows share one pass over a panel of weights, and when
    /// there are fewer, a row takes `P` panels at once. Output row `r` starts
    /// at `out[r * stride]`.
    #[inline(always)]
    fn matrix<const R: usize, const P: usize>(
        &self,
        inputs: &Inputs,
        bias: &[Panel],
        out: &mut [f32],
        stride: usize,
    ) {
        let panels = self.b.panels.len();
        if inputs.rows >= R {
            // Panels outside: one panel's weights stay in L1 for all the rows.
            for p in 0..panels {
                for r in (0..inputs.rows).step_by(R) {
                    // The last tile overlaps its neighbour instead of leaving
                    // rows over, and recomputes the same bits for them.
                    let r = r.min(inputs.rows - R);
                    self.tile::<R, 1>(inputs, r, p, bias, out, stride);
                }
            }
            return;
        }
        for r in 0..inputs.rows {
            // A lone row has too few accumulators to keep the adders busy, so
            // it takes several panels at once.
            let mut p = 0;
            while p + P <= panels {
                self.tile::<1, P>(inputs, r, p, bias, out, stride);
                p += P;
            }
            while P > 4 && p + 4 <= panels {
                self.tile::<1, 4>(inputs, r, p, bias, out, stride);
                p += 4;
            }
            while p < panels {
                self.tile::<1, 1>(inputs, r, p, bias, out, stride);
                p += 1;
            }
        }
    }

    /// Rows `row..row + R` of panels `panel..panel + P`.
    #[inline(always)]
    fn tile<const R: usize, const P: usize>(
        &self,
        inputs: &Inputs,
        row: usize,
        panel: usize,
        bias: &[Panel],
        out: &mut [f32],
        stride: usize,
    ) {
        let start: [Panel; P] = bias[panel..panel + P].try_into().expect("P panels");
        let acc = self.accumulate::<R, P>(inputs, row, panel, start);
        let width = (P * LANES).min(stride - panel * LANES);
        unrolled!(r < R => {
            let from = (row + r) * stride + panel * LANES;
            out[from..from + width].copy_from_slice(&acc[r].as_flattened()[..width]);
        });
    }

    /// The accumulators are a local, taken and returned by value, so that they
    /// live in registers for the whole pass.
    ///
    /// No `std::array::from_fn` here or in the callers: its closure is not
    /// inlined into the per-instruction-set copies, which costs the kernel
    /// most of its speed. Nor gathering the `R` inputs of a column into an
    /// array first, which AVX-512 turns into gather instructions.
    #[inline(always)]
    fn accumulate<const R: usize, const P: usize>(
        &self,
        inputs: &Inputs,
        row: usize,
        panel: usize,
        start: [Panel; P],
    ) -> [[Panel; P]; R] {
        let mut acc = [start; R];
        let mut column = inputs.first_column;
        for part in inputs.parts {
            let width = part.len() / inputs.rows;
            let mut x: [&[f32]; R] = [&[]; R];
            for (r, x) in x.iter_mut().enumerate() {
                *x = &part[(row + r) * width..][..width];
            }
            let mut w: [&[Panel]; P] = [&[]; P];
            for (p, w) in w.iter_mut().enumerate() {
                *w = &self.w[(panel + p) * self.n_in + column..][..width];
            }
            for i in 0..width {
                // Observations are mostly zeros, and a single row can skip
                // them: the weights are finite, so they add nothing.
                if R == 1 && x[0][i] == 0.0 {
                    continue;
                }
                let mut weights = [[0.0; LANES]; P];
                for p in 0..P {
                    weights[p] = w[p][i];
                }
                unrolled!(r < R => {
                    let value = x[r][i];
                    unrolled!(p < P => {
                        for (a, &weight) in acc[r][p].iter_mut().zip(&weights[p]) {
                            *a += value * weight;
                        }
                    });
                });
            }
            column += width;
        }
        acc
    }
}

pub(crate) struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

/// The sum of `f(x)` over `x`, as [`LANES`] partial sums added pairwise: the
/// same order on every instruction set, and one that vectorises.
#[inline(always)]
fn sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut acc = [0.0; LANES];
    let (panels, rest) = x.as_chunks::<LANES>();
    for panel in panels {
        for (a, &v) in acc.iter_mut().zip(panel) {
            *a += f(v);
        }
    }
    for (a, &v) in acc.iter_mut().zip(rest) {
        *a += f(v);
    }
    let mut half = LANES / 2;
    while half > 0 {
        for i in 0..half {
            acc[i] += acc[i + half];
        }
        half /= 2;
    }
    acc[0]
}

impl LayerNorm {
    #[inline(always)]
    pub fn forward(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = sum(x, |v| v) / n;
        let var = sum(x, |v| (v - mean) * (v - mean)) / n;
        let scale = 1.0 / (var + 1e-5).sqrt();
        for ((v, &w), &b) in x.iter_mut().zip(&self.w).zip(&self.b) {
            *v = (*v - mean) * scale * w + b;
        }
    }
}

#[inline(always)]
pub(crate) fn relu(x: &mut [f32]) {
    for v in x {
        *v = v.max(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tile shape, against the textbook triple loop in the same order.
    #[test]
    fn matches_the_triple_loop_for_every_shape() {
        let mut state = catan_core::rng::seed_state(4);
        let mut random = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| catan_core::rng::next_u32(&mut state) as f32 / u32::MAX as f32 - 0.5)
                .collect()
        };
        for (n_in, n_out) in [(37, 1), (37, 16), (37, 72), (90, 97)] {
            for rows in [1, 2, 3, 4, 7, 8, 9, 19] {
                let params = random(n_in * n_out + n_out);
                let (weights, bias) = params.split_at(n_in * n_out);
                let lin = Params(&params).linear(n_in, n_out);
                let tail = random(5);
                let local = n_in - tail.len();
                let mut x = random(rows * local);
                for v in x.iter_mut().step_by(3) {
                    *v = 0.0;
                }
                // The parts are two column blocks of `x`, each with all rows.
                let cut = local / 3;
                let part = |from: usize, to: usize| -> Vec<f32> {
                    x.chunks_exact(local)
                        .flat_map(|r| &r[from..to])
                        .copied()
                        .collect()
                };
                let (a, b) = (part(0, cut), part(cut, local));

                let want = |r: usize, o: usize| {
                    let row = &weights[o * n_in..][..n_in];
                    let mut sum = bias[o];
                    for (&w, &v) in row[local..].iter().zip(&tail) {
                        sum += v * w;
                    }
                    for (&w, &v) in row.iter().zip(&x[r * local..][..local]) {
                        sum += v * w;
                    }
                    sum.to_bits()
                };
                for isa in Isa::available() {
                    let mut folded = Bias::default();
                    lin.fold(isa, &tail, &mut folded);
                    let mut got = vec![0.0; rows * n_out];
                    lin.forward(isa, &[&a, &b], &folded, &mut got);
                    for (at, v) in got.iter().enumerate() {
                        assert_eq!(
                            v.to_bits(),
                            want(at / n_out, at % n_out),
                            "{isa:?}, {n_in}x{n_out}, {rows} rows, at {at}"
                        );
                    }
                }
            }
        }
    }
}

//! The two primitives both networks are built from.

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
        // Stored `[in][out]`, so the inner loop of `forward` runs over a
        // contiguous row and vectorises without reassociating any sum.
        let mut w = vec![0.0; n_in * n_out];
        for o in 0..n_out {
            for i in 0..n_in {
                w[i * n_out + o] = torch[o * n_in + i];
            }
        }
        Linear {
            n_out,
            w,
            b: self.take(n_out).to_vec(),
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
    n_out: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    /// `out = W · concat(parts) + b`, without materialising the concatenation.
    ///
    /// On x86-64 the same loop is also compiled for AVX2 and picked at run time.
    /// Deliberately without FMA: eight lanes of the same multiplies and adds
    /// give bit-identical results on every machine, fusing them would not.
    pub fn forward(&self, parts: &[&[f32]], out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU was just asked.
            return unsafe { self.forward_avx2(parts, out) };
        }
        self.forward_portable(parts, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn forward_avx2(&self, parts: &[&[f32]], out: &mut [f32]) {
        self.forward_portable(parts, out);
    }

    #[inline(always)]
    fn forward_portable(&self, parts: &[&[f32]], out: &mut [f32]) {
        let out = &mut out[..self.n_out];
        out.copy_from_slice(&self.b);
        let mut rows = self.w.chunks_exact(self.n_out);
        for part in parts {
            for &x in *part {
                let row = rows.next().expect("input wider than the layer");
                for (o, &w) in out.iter_mut().zip(row) {
                    *o += x * w;
                }
            }
        }
        debug_assert!(rows.next().is_none(), "input narrower than the layer");
    }
}

pub(crate) struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    pub fn forward(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let scale = 1.0 / (var + 1e-5).sqrt();
        for ((v, &w), &b) in x.iter_mut().zip(&self.w).zip(&self.b) {
            *v = (*v - mean) * scale * w + b;
        }
    }
}

pub(crate) fn relu(x: &mut [f32]) {
    for v in x {
        *v = v.max(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever `forward` dispatches to computes what the portable loop does,
    /// to the bit.
    #[test]
    fn dispatched_and_portable_agree() {
        let (n_in, n_out) = (37, 29);
        let mut state = catan_core::rng::seed_state(4);
        let mut random = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| catan_core::rng::next_u32(&mut state) as f32 / u32::MAX as f32 - 0.5)
                .collect()
        };
        let params = random(n_in * n_out + n_out);
        let x = random(n_in);
        let lin = Params(&params).linear(n_in, n_out);
        let (mut a, mut b) = (vec![0.0; n_out], vec![0.0; n_out]);
        lin.forward(&[&x[..11], &x[11..]], &mut a);
        lin.forward_portable(&[&x], &mut b);
        assert_eq!(a, b);
    }
}

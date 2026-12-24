//! The two forward passes.

use std::path::Path;

use catan_core::action::{
    ACTION_SPACE, K_BUILD_CITY, K_BUILD_ROAD, K_BUILD_SETTLEMENT, K_MOVE_ROBBER,
};
use catan_core::topology::{
    EDGE_ENDS, HEX_INTERSECTIONS, INTERSECTION_DEGREE, INTERSECTION_EDGES, INTERSECTION_HEX_COUNT,
    INTERSECTION_HEXES, N_EDGES, N_HEXES, N_INTERSECTIONS as N_VERTICES,
};

use crate::format::{Arch, Error, Header, invalid};
use crate::layers::{Bias, Isa, LayerNorm, Linear, Params, relu};

/// One position, already encoded. Row-major: `hex` is `[19, f_hex]`, and so on.
#[derive(Clone, Copy)]
pub struct Observation<'a> {
    pub hex: &'a [f32],
    pub vertex: &'a [f32],
    pub edge: &'a [f32],
    pub global: &'a [f32],
}

impl<'a> Observation<'a> {
    /// Split a flat row: hex, vertex, edge and global, in that order.
    ///
    /// # Panics
    /// If `flat` is not `header.flat_input()` long.
    pub fn from_flat(header: &Header, flat: &'a [f32]) -> Observation<'a> {
        assert_eq!(flat.len(), header.flat_input(), "flat observation");
        let (hex, rest) = flat.split_at(N_HEXES * header.f_hex as usize);
        let (vertex, rest) = rest.split_at(N_VERTICES * header.f_vertex as usize);
        let (edge, global) = rest.split_at(N_EDGES * header.f_edge as usize);
        Observation {
            hex,
            vertex,
            edge,
            global,
        }
    }
}

// The GNN's policy head writes these four kinds by position.
const _: () = assert!(
    K_BUILD_SETTLEMENT == 0 && K_BUILD_CITY == 1 && K_BUILD_ROAD == 2 && K_MOVE_ROBBER == 3
);

/// What a network says about a position. Nothing is masked or normalised.
pub struct Output {
    pub policy: [f32; ACTION_SPACE],
    /// Logits over the winner, in the seat order the features use.
    pub value: [f32; 4],
    pub aux: Vec<f32>,
}

impl Default for Output {
    fn default() -> Self {
        Output {
            policy: [0.0; ACTION_SPACE],
            value: [0.0; 4],
            aux: Vec::new(),
        }
    }
}

/// Working memory, reused between calls. One per thread; it resizes itself to
/// whatever network it is handed.
#[derive(Default)]
pub struct Scratch {
    cur: Entities,
    next: Entities,
    /// Messages, one matrix per kind of sender and receiver.
    to_vertex_hex: Vec<f32>,
    to_vertex_edge: Vec<f32>,
    to_edge: Vec<f32>,
    to_hex: Vec<f32>,
    /// The three means the global node receives, then the heads' hidden layer.
    pooled: Vec<f32>,
    /// A layer's bias with the inputs shared by all rows folded in.
    bias: Bias,
}

/// One embedding per hex, vertex, edge and for the whole game.
#[derive(Default)]
struct Entities {
    h: Vec<f32>,
    v: Vec<f32>,
    e: Vec<f32>,
    g: Vec<f32>,
}

impl Entities {
    fn resize(&mut self, d: usize) {
        self.h.resize(N_HEXES * d, 0.0);
        self.v.resize(N_VERTICES * d, 0.0);
        self.e.resize(N_EDGES * d, 0.0);
        self.g.resize(d, 0.0);
    }
}

struct Block {
    vertex: (Linear, LayerNorm),
    edge: (Linear, LayerNorm),
    hex: (Linear, LayerNorm),
    global: (Linear, LayerNorm),
}

struct Gnn {
    embed_hex: Linear,
    embed_vertex: Linear,
    embed_edge: Linear,
    embed_global: Linear,
    blocks: Vec<Block>,
    vertex_policy: Linear,
    edge_policy: Linear,
    hex_policy: Linear,
    global_policy: Linear,
    value: (Linear, Linear),
    aux: (Linear, Linear),
}

struct Mlp {
    hidden: Vec<Linear>,
    policy: Linear,
    value: Linear,
    aux: Linear,
}

enum Body {
    Mlp(Box<Mlp>),
    Gnn(Box<Gnn>),
}

/// A loaded network. Immutable, so one copy serves every thread.
pub struct Network {
    header: Header,
    params: Vec<f32>,
    body: Body,
}

/// `dst = mean of src[i] for i in ids`, over `d`-wide rows.
#[inline(always)]
fn mean_rows(src: &[f32], ids: impl ExactSizeIterator<Item = usize>, dst: &mut [f32]) {
    let d = dst.len();
    let scale = 1.0 / ids.len() as f32;
    dst.fill(0.0);
    for i in ids {
        for (o, &x) in dst.iter_mut().zip(&src[i * d..(i + 1) * d]) {
            *o += x;
        }
    }
    for o in dst {
        *o *= scale;
    }
}

/// `out = LN(prev + relu(out))`, row by row.
#[inline(always)]
fn residual(norm: &LayerNorm, prev: &[f32], out: &mut [f32], d: usize) {
    relu(out);
    for (o, &p) in out.iter_mut().zip(prev) {
        *o += p;
    }
    for row in out.chunks_exact_mut(d) {
        norm.forward(row);
    }
}

#[inline(always)]
pub(crate) fn corners(hex: usize) -> [usize; 6] {
    let mut mask = HEX_INTERSECTIONS[hex];
    let mut corners = [0; 6];
    for corner in &mut corners {
        *corner = mask.trailing_zeros() as usize;
        mask &= mask - 1;
    }
    corners
}

impl Gnn {
    fn load(h: &Header, p: &mut Params) -> Gnn {
        let d = h.width as usize;
        let embed_hex = p.linear(h.f_hex as usize, d);
        let embed_vertex = p.linear(h.f_vertex as usize, d);
        let embed_edge = p.linear(h.f_edge as usize, d);
        let embed_global = p.linear(h.f_global as usize, d);
        let blocks = (0..h.layers)
            .map(|_| Block {
                vertex: (p.linear(4 * d, d), p.layer_norm(d)),
                edge: (p.linear(3 * d, d), p.layer_norm(d)),
                hex: (p.linear(3 * d, d), p.layer_norm(d)),
                global: (p.linear(4 * d, d), p.layer_norm(d)),
            })
            .collect();
        Gnn {
            embed_hex,
            embed_vertex,
            embed_edge,
            embed_global,
            blocks,
            vertex_policy: p.linear(d, 2),
            edge_policy: p.linear(d, 1),
            hex_policy: p.linear(d, 1),
            global_policy: p.linear(d, ACTION_SPACE - (2 * N_VERTICES + N_EDGES + N_HEXES)),
            value: (p.linear(d, d), p.linear(d, 4)),
            aux: (p.linear(d, d), p.linear(d, h.aux_dim as usize)),
        }
    }

    #[inline(always)]
    fn forward(&self, isa: Isa, hd: &Header, obs: Observation, s: &mut Scratch, out: &mut Output) {
        let d = hd.width as usize;
        s.cur.resize(d);
        s.next.resize(d);
        s.to_vertex_hex.resize(N_VERTICES * d, 0.0);
        s.to_vertex_edge.resize(N_VERTICES * d, 0.0);
        s.to_edge.resize(N_EDGES * d, 0.0);
        s.to_hex.resize(N_HEXES * d, 0.0);
        s.pooled.resize(3 * d, 0.0);
        let Scratch {
            cur,
            next,
            to_vertex_hex,
            to_vertex_edge,
            to_edge,
            to_hex,
            pooled,
            bias,
        } = s;

        for (lin, x, y) in [
            (&self.embed_hex, obs.hex, &mut cur.h),
            (&self.embed_vertex, obs.vertex, &mut cur.v),
            (&self.embed_edge, obs.edge, &mut cur.e),
            (&self.embed_global, obs.global, &mut cur.g),
        ] {
            lin.forward(isa, &[x], lin.bias(), y);
            relu(y);
        }

        for block in &self.blocks {
            for (i, (from_hex, from_edge)) in to_vertex_hex
                .chunks_exact_mut(d)
                .zip(to_vertex_edge.chunks_exact_mut(d))
                .enumerate()
            {
                let hexes = &INTERSECTION_HEXES[i][..INTERSECTION_HEX_COUNT[i] as usize];
                mean_rows(&cur.h, hexes.iter().map(|&h| h as usize), from_hex);
                let edges = &INTERSECTION_EDGES[i][..INTERSECTION_DEGREE[i] as usize];
                mean_rows(&cur.e, edges.iter().map(|&e| e as usize), from_edge);
            }
            for (k, o) in to_edge.chunks_exact_mut(d).enumerate() {
                let (a, b) = EDGE_ENDS[k];
                mean_rows(&cur.v, [a as usize, b as usize].into_iter(), o);
            }
            for (j, o) in to_hex.chunks_exact_mut(d).enumerate() {
                mean_rows(&cur.v, corners(j).into_iter(), o);
            }
            let (from_v, rest) = pooled.split_at_mut(d);
            let (from_e, from_h) = rest.split_at_mut(d);
            mean_rows(&cur.v, 0..N_VERTICES, from_v);
            mean_rows(&cur.e, 0..N_EDGES, from_e);
            mean_rows(&cur.h, 0..N_HEXES, from_h);

            // `g` is the last input of every node's update and the same for
            // all of them, so its share goes into the bias once per layer.
            let (lin, norm) = &block.vertex;
            lin.fold(isa, &cur.g, bias);
            lin.forward(
                isa,
                &[&cur.v, to_vertex_hex, to_vertex_edge],
                bias,
                &mut next.v,
            );
            residual(norm, &cur.v, &mut next.v, d);

            let (lin, norm) = &block.edge;
            lin.fold(isa, &cur.g, bias);
            lin.forward(isa, &[&cur.e, to_edge], bias, &mut next.e);
            residual(norm, &cur.e, &mut next.e, d);

            let (lin, norm) = &block.hex;
            lin.fold(isa, &cur.g, bias);
            lin.forward(isa, &[&cur.h, to_hex], bias, &mut next.h);
            residual(norm, &cur.h, &mut next.h, d);

            let (lin, norm) = &block.global;
            lin.forward(
                isa,
                &[&cur.g, from_v, from_e, from_h],
                lin.bias(),
                &mut next.g,
            );
            residual(norm, &cur.g, &mut next.g, d);

            std::mem::swap(cur, next);
        }

        let (settlements, rest) = out.policy.split_at_mut(N_VERTICES);
        let (cities, rest) = rest.split_at_mut(N_VERTICES);
        let (roads, rest) = rest.split_at_mut(N_EDGES);
        let (robber, global) = rest.split_at_mut(N_HEXES);
        let mut pairs = [0.0; 2 * N_VERTICES];
        self.vertex_policy
            .forward(isa, &[&cur.v], self.vertex_policy.bias(), &mut pairs);
        for ((pair, s), c) in pairs.as_chunks::<2>().0.iter().zip(settlements).zip(cities) {
            [*s, *c] = *pair;
        }
        self.edge_policy
            .forward(isa, &[&cur.e], self.edge_policy.bias(), roads);
        self.hex_policy
            .forward(isa, &[&cur.h], self.hex_policy.bias(), robber);
        self.global_policy
            .forward(isa, &[&cur.g], self.global_policy.bias(), global);

        out.aux.resize(hd.aux_dim as usize, 0.0);
        let hidden = &mut pooled[..d];
        for ((first, second), y) in [
            (&self.value, &mut out.value[..]),
            (&self.aux, &mut out.aux[..]),
        ] {
            first.forward(isa, &[&cur.g], first.bias(), hidden);
            relu(hidden);
            second.forward(isa, &[hidden], second.bias(), y);
        }
    }
}

impl Mlp {
    fn load(h: &Header, p: &mut Params) -> Mlp {
        let d = h.width as usize;
        Mlp {
            hidden: (0..h.layers)
                .map(|i| p.linear(if i == 0 { h.flat_input() } else { d }, d))
                .collect(),
            policy: p.linear(d, ACTION_SPACE),
            value: p.linear(d, 4),
            aux: p.linear(d, h.aux_dim as usize),
        }
    }

    #[inline(always)]
    fn forward(&self, isa: Isa, hd: &Header, obs: Observation, s: &mut Scratch, out: &mut Output) {
        let d = hd.width as usize;
        s.cur.g.resize(d, 0.0);
        s.next.g.resize(d, 0.0);
        let (cur, next) = (&mut s.cur.g, &mut s.next.g);
        for (i, lin) in self.hidden.iter().enumerate() {
            if i == 0 {
                let parts = [obs.hex, obs.vertex, obs.edge, obs.global];
                lin.forward(isa, &parts, lin.bias(), cur);
            } else {
                lin.forward(isa, &[cur], lin.bias(), next);
                std::mem::swap(cur, next);
            }
            relu(cur);
        }
        out.aux.resize(hd.aux_dim as usize, 0.0);
        for (lin, y) in [
            (&self.policy, &mut out.policy[..]),
            (&self.value, &mut out.value[..]),
            (&self.aux, &mut out.aux[..]),
        ] {
            lin.forward(isa, &[cur], lin.bias(), y);
        }
    }
}

impl Network {
    /// Build a network from parameters in `FORMAT.md` order.
    pub fn from_params(header: Header, params: Vec<f32>) -> Result<Network, Error> {
        header.validate()?;
        if params.len() as u64 != header.n_params() {
            return Err(invalid(format!(
                "{} parameters, these dimensions need {}",
                params.len(),
                header.n_params()
            )));
        }
        // The kernel skips zero inputs, which would hide a NaN behind one.
        if params.iter().any(|p| !p.is_finite()) {
            return Err(invalid("non-finite weight"));
        }
        let mut reader = Params(&params);
        let body = match header.arch {
            Arch::Mlp => Body::Mlp(Box::new(Mlp::load(&header, &mut reader))),
            Arch::Gnn => Body::Gnn(Box::new(Gnn::load(&header, &mut reader))),
        };
        assert!(reader.0.is_empty(), "n_params disagrees with the loader");
        Ok(Network {
            header,
            params,
            body,
        })
    }

    /// Small random weights: an untrained opponent for smoke tests and
    /// benchmarks, deterministic in `seed`.
    pub fn random(header: Header, seed: u64) -> Result<Network, Error> {
        header.validate()?;
        let mut rng = catan_core::rng::seed_state(seed);
        let params = (0..header.n_params())
            .map(|_| (catan_core::rng::next_u32(&mut rng) as f32 / u32::MAX as f32 - 0.5) * 0.2)
            .collect();
        Network::from_params(header, params)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Network, Error> {
        let (header, params) = Header::decode(bytes)?;
        Network::from_params(header, params)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.header.encode(&self.params)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Network, Error> {
        Network::from_bytes(&std::fs::read(path)?)
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    /// # Panics
    /// If an observation array does not have the size the header declares.
    pub fn forward(&self, obs: Observation, scratch: &mut Scratch, out: &mut Output) {
        self.forward_on(Isa::detect(), obs, scratch, out);
    }

    /// [`Network::forward`] with the copy compiled for `isa`. The output does
    /// not depend on it.
    fn forward_on(&self, isa: Isa, obs: Observation, scratch: &mut Scratch, out: &mut Output) {
        let h = &self.header;
        assert_eq!(obs.hex.len(), N_HEXES * h.f_hex as usize, "hex features");
        assert_eq!(
            obs.vertex.len(),
            N_VERTICES * h.f_vertex as usize,
            "vertex features"
        );
        assert_eq!(obs.edge.len(), N_EDGES * h.f_edge as usize, "edge features");
        assert_eq!(obs.global.len(), h.f_global as usize, "global features");
        match isa {
            Isa::Baseline => self.forward_body(isa, obs, scratch, out),
            // SAFETY: `Isa::available` asked the CPU before handing these out.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { self.forward_avx2(isa, obs, scratch, out) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => unsafe { self.forward_avx512(isa, obs, scratch, out) },
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn forward_avx2(&self, isa: Isa, obs: Observation, s: &mut Scratch, out: &mut Output) {
        self.forward_body(isa, obs, s, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    fn forward_avx512(&self, isa: Isa, obs: Observation, s: &mut Scratch, out: &mut Output) {
        self.forward_body(isa, obs, s, out);
    }

    /// Everything around the matrix kernel, which `isa` also selects.
    #[inline(always)]
    fn forward_body(&self, isa: Isa, obs: Observation, s: &mut Scratch, out: &mut Output) {
        match &self.body {
            Body::Mlp(m) => m.forward(isa, &self.header, obs, s, out),
            Body::Gnn(g) => g.forward(isa, &self.header, obs, s, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every copy of the forward pass this CPU can run agrees to the bit.
    #[test]
    fn every_instruction_set_agrees() {
        for (arch, width, layers) in [(Arch::Gnn, 64, 3), (Arch::Gnn, 21, 2), (Arch::Mlp, 72, 2)] {
            let header = Header {
                arch,
                obs_schema: 0,
                f_hex: 19,
                f_vertex: 25,
                f_edge: 6,
                f_global: 190,
                width,
                layers,
                aux_dim: 5,
            };
            let net = Network::random(header, 11).unwrap();
            // Mostly zeros, like a real observation.
            let input: Vec<f32> = (0..header.flat_input())
                .map(|i| {
                    if i % 5 == 0 {
                        (i % 11) as f32 / 11.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let obs = Observation::from_flat(&header, &input);
            let mut scratch = Scratch::default();
            let mut bits = |isa| -> Vec<u32> {
                let mut out = Output::default();
                net.forward_on(isa, obs, &mut scratch, &mut out);
                let all = out.policy.iter().chain(&out.value).chain(&out.aux);
                all.map(|v| v.to_bits()).collect()
            };
            let baseline = bits(Isa::Baseline);
            for isa in Isa::available() {
                assert_eq!(bits(isa), baseline, "{arch:?} {width}x{layers}, {isa:?}");
            }
        }
    }
}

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
use crate::layers::{LayerNorm, Linear, Params, relu};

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
    msg_a: Vec<f32>,
    msg_b: Vec<f32>,
    msg_c: Vec<f32>,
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

/// `out = LN(prev + relu(lin(parts)))`.
fn residual(layer: &(Linear, LayerNorm), parts: &[&[f32]], prev: &[f32], out: &mut [f32]) {
    layer.0.forward(parts, out);
    relu(out);
    for (o, &p) in out.iter_mut().zip(prev) {
        *o += p;
    }
    layer.1.forward(out);
}

pub(crate) fn corners(hex: usize) -> [usize; 6] {
    let mut mask = HEX_INTERSECTIONS[hex];
    std::array::from_fn(|_| {
        let v = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        v
    })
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

    fn forward(&self, hd: &Header, obs: Observation, s: &mut Scratch, out: &mut Output) {
        let d = hd.width as usize;
        s.cur.resize(d);
        s.next.resize(d);
        s.msg_a.resize(d, 0.0);
        s.msg_b.resize(d, 0.0);
        s.msg_c.resize(d, 0.0);

        fn embed(lin: &Linear, x: &[f32], n_in: usize, out: &mut [f32], d: usize) {
            for (row, o) in x.chunks_exact(n_in).zip(out.chunks_exact_mut(d)) {
                lin.forward(&[row], o);
                relu(o);
            }
        }
        embed(&self.embed_hex, obs.hex, hd.f_hex as usize, &mut s.cur.h, d);
        embed(
            &self.embed_vertex,
            obs.vertex,
            hd.f_vertex as usize,
            &mut s.cur.v,
            d,
        );
        embed(
            &self.embed_edge,
            obs.edge,
            hd.f_edge as usize,
            &mut s.cur.e,
            d,
        );
        embed(
            &self.embed_global,
            obs.global,
            hd.f_global as usize,
            &mut s.cur.g,
            d,
        );

        let Scratch {
            cur,
            next,
            msg_a,
            msg_b,
            msg_c,
        } = s;

        for block in &self.blocks {
            for (i, o) in next.v.chunks_exact_mut(d).enumerate() {
                let hexes = &INTERSECTION_HEXES[i][..INTERSECTION_HEX_COUNT[i] as usize];
                mean_rows(&cur.h, hexes.iter().map(|&h| h as usize), msg_a);
                let edges = &INTERSECTION_EDGES[i][..INTERSECTION_DEGREE[i] as usize];
                mean_rows(&cur.e, edges.iter().map(|&e| e as usize), msg_b);
                let me = &cur.v[i * d..(i + 1) * d];
                residual(&block.vertex, &[me, msg_a, msg_b, &cur.g], me, o);
            }
            for (k, o) in next.e.chunks_exact_mut(d).enumerate() {
                let (a, b) = EDGE_ENDS[k];
                mean_rows(&cur.v, [a as usize, b as usize].into_iter(), msg_a);
                let me = &cur.e[k * d..(k + 1) * d];
                residual(&block.edge, &[me, msg_a, &cur.g], me, o);
            }
            for (j, o) in next.h.chunks_exact_mut(d).enumerate() {
                mean_rows(&cur.v, corners(j).into_iter(), msg_a);
                let me = &cur.h[j * d..(j + 1) * d];
                residual(&block.hex, &[me, msg_a, &cur.g], me, o);
            }
            mean_rows(&cur.v, 0..N_VERTICES, msg_a);
            mean_rows(&cur.e, 0..N_EDGES, msg_b);
            mean_rows(&cur.h, 0..N_HEXES, msg_c);
            residual(
                &block.global,
                &[&cur.g, msg_a, msg_b, msg_c],
                &cur.g,
                &mut next.g,
            );
            std::mem::swap(cur, next);
        }

        let (settlements, rest) = out.policy.split_at_mut(N_VERTICES);
        let (cities, rest) = rest.split_at_mut(N_VERTICES);
        let (roads, rest) = rest.split_at_mut(N_EDGES);
        let (robber, global) = rest.split_at_mut(N_HEXES);
        for (i, row) in cur.v.chunks_exact(d).enumerate() {
            let mut two = [0.0; 2];
            self.vertex_policy.forward(&[row], &mut two);
            settlements[i] = two[0];
            cities[i] = two[1];
        }
        for (row, o) in cur.e.chunks_exact(d).zip(roads.chunks_exact_mut(1)) {
            self.edge_policy.forward(&[row], o);
        }
        for (row, o) in cur.h.chunks_exact(d).zip(robber.chunks_exact_mut(1)) {
            self.hex_policy.forward(&[row], o);
        }
        self.global_policy.forward(&[&cur.g], global);

        self.value.0.forward(&[&cur.g], msg_a);
        relu(msg_a);
        self.value.1.forward(&[msg_a], &mut out.value);
        out.aux.resize(hd.aux_dim as usize, 0.0);
        self.aux.0.forward(&[&cur.g], msg_a);
        relu(msg_a);
        self.aux.1.forward(&[msg_a], &mut out.aux);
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

    fn forward(&self, hd: &Header, obs: Observation, s: &mut Scratch, out: &mut Output) {
        let d = hd.width as usize;
        s.cur.g.resize(d, 0.0);
        s.next.g.resize(d, 0.0);
        let (cur, next) = (&mut s.cur.g, &mut s.next.g);
        for (i, lin) in self.hidden.iter().enumerate() {
            if i == 0 {
                lin.forward(&[obs.hex, obs.vertex, obs.edge, obs.global], cur);
            } else {
                lin.forward(&[cur], next);
                std::mem::swap(cur, next);
            }
            relu(cur);
        }
        self.policy.forward(&[cur], &mut out.policy);
        self.value.forward(&[cur], &mut out.value);
        out.aux.resize(hd.aux_dim as usize, 0.0);
        self.aux.forward(&[cur], &mut out.aux);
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
        let h = &self.header;
        assert_eq!(obs.hex.len(), N_HEXES * h.f_hex as usize, "hex features");
        assert_eq!(
            obs.vertex.len(),
            N_VERTICES * h.f_vertex as usize,
            "vertex features"
        );
        assert_eq!(obs.edge.len(), N_EDGES * h.f_edge as usize, "edge features");
        assert_eq!(obs.global.len(), h.f_global as usize, "global features");
        match &self.body {
            Body::Mlp(m) => m.forward(h, obs, scratch, out),
            Body::Gnn(g) => g.forward(h, obs, scratch, out),
        }
    }
}

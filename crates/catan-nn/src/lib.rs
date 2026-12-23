//! Inference for the Catan policy/value networks, with no Python and no
//! dependency beyond the engine.
//!
//! The weight format and the exact arithmetic of both networks are specified in
//! `FORMAT.md`; `tools/ctnn_reference.py` is the PyTorch side of the same page.
//! This crate does not know how a position becomes features: the caller encodes,
//! and the header's `obs_schema` records which encoder the weights expect.

pub mod format;
mod layers;
mod net;

pub use format::{Arch, Error, Header};
pub use net::{Network, Observation, Output, Scratch, softmax};

use catan_core::topology::{EDGE_ENDS, HEX_INTERSECTIONS, N_EDGES, N_HEXES};

/// The adjacency the PyTorch side needs, as the content of
/// `tools/topology.json`.
pub fn topology_json() -> String {
    let edges: Vec<String> = (0..N_EDGES)
        .map(|e| format!("[{}, {}]", EDGE_ENDS[e].0, EDGE_ENDS[e].1))
        .collect();
    let hexes: Vec<String> = (0..N_HEXES)
        .map(|h| {
            let mut mask = HEX_INTERSECTIONS[h];
            let mut vs = Vec::with_capacity(6);
            while mask != 0 {
                vs.push(mask.trailing_zeros().to_string());
                mask &= mask - 1;
            }
            format!("[{}]", vs.join(", "))
        })
        .collect();
    format!(
        "{{\n  \"edge_ends\": [{}],\n  \"hex_vertices\": [{}]\n}}\n",
        edges.join(", "),
        hexes.join(", ")
    )
}

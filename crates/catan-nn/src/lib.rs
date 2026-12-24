//! Inference for the Catan policy/value networks, with no Python and no
//! dependency beyond the engine.
//!
//! The weight format and the exact arithmetic of both networks are specified in
//! `FORMAT.md`; `tools/ctnn_reference.py` is the PyTorch side of the same page.
//! This crate does not know how a position becomes features: the caller encodes,
//! and the header's `obs_schema` records which encoder the weights expect.
//!
//! The widest instruction set the CPU has is picked at run time, and the output
//! is the same to the bit whichever it is.

pub mod format;
mod layers;
mod net;

pub use format::{Arch, Error, Header};
pub use net::{Network, Observation, Output, Scratch};

use catan_core::topology::{EDGE_ENDS, N_EDGES, N_HEXES};

/// The adjacency the PyTorch side needs, as the content of
/// `tools/topology.json`.
pub fn topology_json() -> String {
    let edges: Vec<String> = (0..N_EDGES)
        .map(|e| format!("[{}, {}]", EDGE_ENDS[e].0, EDGE_ENDS[e].1))
        .collect();
    let hexes: Vec<String> = (0..N_HEXES)
        .map(|h| format!("[{}]", net::corners(h).map(|v| v.to_string()).join(", ")))
        .collect();
    format!(
        "{{\n  \"edge_ends\": [{}],\n  \"hex_vertices\": [{}]\n}}\n",
        edges.join(", "),
        hexes.join(", ")
    )
}

//! Regenerate `tools/topology.json`:
//! `cargo run -p catan-nn --example dump_topology > crates/catan-nn/tools/topology.json`

fn main() {
    print!("{}", catan_nn::topology_json());
}

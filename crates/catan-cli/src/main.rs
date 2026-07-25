use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("dump") => {
            cmd_dump(args.get(1).map(String::as_str));
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("usage: catan-cli <command>\n\ncommands:\n  dump topology");
            ExitCode::FAILURE
        }
    }
}

fn cmd_dump(what: Option<&str>) {
    use catan_core::topology::*;
    match what {
        Some("topology") | None => {
            println!("hexes={N_HEXES} intersections={N_INTERSECTIONS} edges={N_EDGES}");
            println!("\nHEX_INTERSECTIONS: [u64; {N_HEXES}] = [");
            for (h, m) in HEX_INTERSECTIONS.iter().enumerate() {
                let (q, r) = HEX_COORDS[h];
                println!("    0x{m:016x}, // {h:2} at ({q:2},{r:2})");
            }
            println!("];");
            println!("\nEDGE_ENDS: [(u8, u8); {N_EDGES}] = [");
            for (e, (a, b)) in EDGE_ENDS.iter().enumerate() {
                println!("    ({a:2}, {b:2}), // {e:2}");
            }
            println!("];");
        }
        Some(other) => eprintln!("unknown dump target: {other}"),
    }
}

//! A shim. Everything is in the library half of this crate, so that it can be
//! tested — see `src/lib.rs`.

use std::io::Write;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (stdout, stderr) = (std::io::stdout(), std::io::stderr());
    let (mut out, mut err) = (stdout.lock(), stderr.lock());
    let code = catan_cli::run(&args, &mut out, &mut err);
    // stdout is line-buffered behind a lock; a dropped final flush would truncate
    // the last row of a `dump` piped into a file.
    let _ = out.flush();
    code
}

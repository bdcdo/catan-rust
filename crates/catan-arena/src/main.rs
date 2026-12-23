use std::io::Write;
use std::process::ExitCode;
use std::time::Duration;

use catan_arena::duel::{self, Config, Run, Summary};
use catan_arena::game::GameOptions;
use catan_arena::osp::{self, AgentSession};
use catan_arena::policy::{AgentSpec, BuiltinKind};
use catan_arena::sprt::{Sprt, Verdict, win_probability};

const USAGE: &str = "usage: catan-arena <command> [options]

commands:
  duel    play a fixed number of boards and report
  sprt    play until the sequential test decides
  agent   play as an Open Seat Agent on stdin/stdout

duel and sprt:
  --candidate AGENT   random | weighted | osp:<command>   (required)
  --baseline AGENT    fills the other three seats         (default random)
  --seed N            run seed                            (default 1)
  --boards N          boards, four games each  (duel: 250; sprt: at most 20000)
  --threads N         default: all cores, or 1 with an osp: agent
  --turn-limit N      player turns before a draw          (default 1000)
  --decide-ms N       time per decision of an osp: agent  (default 10000)
  --out FILE          one JSON line per game
sprt:
  --elo0 X --elo1 X   hypotheses                          (default 0 and 30)
  --alpha X --beta X  error rates                         (default 0.05)
agent:
  --policy NAME       random | weighted                   (default weighted)

exit status of sprt: 0 H1 accepted, 1 H0 accepted, 2 undecided. Errors: 64.";

const ERROR: u8 = 64;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, rest)) = args.split_first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(ERROR);
    };
    let result = match command.as_str() {
        "duel" => cmd_match(rest, false),
        "sprt" => cmd_match(rest, true),
        "agent" => cmd_agent(rest),
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(ExitCode::SUCCESS)
        }
        other => Err(format!("unknown command {other:?}\n\n{USAGE}")),
    };
    result.unwrap_or_else(|message| {
        eprintln!("{message}");
        ExitCode::from(ERROR)
    })
}

/// `--name value` pairs. An option nobody asked for is an error: a mistyped
/// `--elo` would otherwise run the default test and look like the requested one.
struct Flags(Vec<(String, String)>);

impl Flags {
    fn parse(args: &[String], known: &[&str]) -> Result<Flags, String> {
        let mut out: Vec<(String, String)> = Vec::new();
        let mut args = args.iter();
        while let Some(name) = args.next() {
            if !known.contains(&name.as_str()) {
                return Err(format!("unknown option {name:?}\n\n{USAGE}"));
            }
            if out.iter().any(|f| f.0 == *name) {
                return Err(format!("{name} given twice"));
            }
            let value = args.next().ok_or_else(|| format!("{name} needs a value"))?;
            out.push((name.clone(), value.clone()));
        }
        Ok(Flags(out))
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.0.iter().find(|f| f.0 == name).map(|f| f.1.as_str())
    }

    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.get(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("{name}: cannot read {v:?}")),
        }
    }
}

fn cmd_match(args: &[String], sequential: bool) -> Result<ExitCode, String> {
    let mut known = vec![
        "--candidate",
        "--baseline",
        "--seed",
        "--boards",
        "--threads",
        "--turn-limit",
        "--decide-ms",
        "--out",
    ];
    if sequential {
        known.extend(["--elo0", "--elo1", "--alpha", "--beta"]);
    }
    let flags = Flags::parse(args, &known)?;
    let candidate = AgentSpec::parse(flags.get("--candidate").ok_or("--candidate is required")?)?;
    let baseline = AgentSpec::parse(flags.get("--baseline").unwrap_or("random"))?;
    let external = [&candidate, &baseline]
        .iter()
        .any(|a| matches!(a, AgentSpec::Osp(_)));
    // Agents sharing cores distort each other's time budgets.
    let cores = if external {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    };
    let config = Config {
        candidate,
        baseline,
        seed: flags.number("--seed", 1)?,
        boards: flags.number("--boards", if sequential { 20_000 } else { 250 })?,
        threads: flags.number("--threads", cores)?,
        game: GameOptions {
            turn_limit: flags.number("--turn-limit", GameOptions::default().turn_limit)?,
            decide: Duration::from_millis(flags.number("--decide-ms", 10_000)?),
        },
    };
    if config.boards == 0 || config.boards > 10_000_000 || config.threads == 0 {
        return Err("--boards must be 1 to 10000000 and --threads at least 1".into());
    }
    let sprt = if sequential {
        let d = Sprt::default();
        let sprt = Sprt {
            elo0: flags.number("--elo0", d.elo0)?,
            elo1: flags.number("--elo1", d.elo1)?,
            alpha: flags.number("--alpha", d.alpha)?,
            beta: flags.number("--beta", d.beta)?,
        };
        sprt.validate()?;
        Some(sprt)
    } else {
        None
    };
    // Open the file before playing, not after hours of it.
    let mut out = match flags.get("--out") {
        Some(path) => Some(std::io::BufWriter::new(
            std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };

    let mut last = std::time::Instant::now();
    let run = duel::run(&config, sprt, |played, tally| {
        if last.elapsed() >= Duration::from_secs(10) {
            last = std::time::Instant::now();
            let llr = sprt.map(|s| format!(", llr {:.2}", s.llr(tally)));
            eprintln!(
                "{played} boards, wins per board {tally:?}{}",
                llr.unwrap_or_default()
            );
        }
    })?;

    if let Some(out) = out.as_mut() {
        for board in &run.boards {
            for line in duel::game_lines(&config, board) {
                writeln!(out, "{line}").map_err(|e| format!("--out: {e}"))?;
            }
        }
        out.flush().map_err(|e| format!("--out: {e}"))?;
    }
    report(&config, &run, sprt)?;
    Ok(match run.verdict {
        None | Some(Verdict::AcceptH1) => ExitCode::SUCCESS,
        Some(Verdict::AcceptH0) => ExitCode::from(1),
        Some(Verdict::Continue) => ExitCode::from(2),
    })
}

fn name_of(agent: &AgentSpec) -> String {
    match agent {
        AgentSpec::Builtin(kind) => kind.name().to_string(),
        AgentSpec::Osp(command) => format!("osp:{command}"),
    }
}

fn report(config: &Config, run: &Run, sprt: Option<Sprt>) -> Result<(), String> {
    let s: Summary =
        duel::summarize(run, config.seed).ok_or("every board was dropped: nothing to report")?;
    let percent = |x: f64| format!("{:.1}%", x * 100.0);
    println!(
        "candidate {}  vs  3x {}   (seed {}, {} boards, {} games)",
        name_of(&config.candidate),
        name_of(&config.baseline),
        config.seed,
        s.boards,
        s.games
    );
    println!(
        "dropped boards {}, candidate forfeits {}, games cut at the turn limit {}",
        s.dropped_boards, s.forfeits, s.truncated
    );
    println!("win rate      {}   (even is 25.0%)", percent(s.win_rate));
    println!(
        "  95% by board  [{}, {}]   <- cluster bootstrap",
        percent(s.bootstrap.low),
        percent(s.bootstrap.high)
    );
    println!(
        "  95% Wilson    [{}, {}]   (treats games as independent)",
        percent(s.wilson.low),
        percent(s.wilson.high)
    );
    println!(
        "Elo from wins          {:+.1}  [{:+.1}, {:+.1}]",
        s.elo, s.elo_interval.low, s.elo_interval.high
    );
    println!(
        "Plackett-Luce rating   {:+.1}  [{:+.1}, {:+.1}]",
        s.rating, s.rating_interval.low, s.rating_interval.high
    );
    println!(
        "victory points         {:.2}  [{:.2}, {:.2}]",
        s.mean_vp, s.vp_interval.low, s.vp_interval.high
    );
    println!(
        "places 1st..4th        {}",
        s.placements.map(percent).join("  ")
    );
    println!("wins by seat 0..3      {:?}", s.wins_by_seat);
    println!(
        "candidate decisions    {}  mean {:.4} ms  max {:.4} ms",
        s.decisions,
        s.mean_decision.as_secs_f64() * 1e3,
        s.max_decision.as_secs_f64() * 1e3
    );
    if let (Some(sprt), Some(verdict)) = (sprt, run.verdict) {
        let (low, high) = sprt.bounds();
        println!(
            "\nSPRT elo0 {} ({}) elo1 {} ({}) alpha {} beta {}",
            sprt.elo0,
            percent(win_probability(sprt.elo0)),
            sprt.elo1,
            percent(win_probability(sprt.elo1)),
            sprt.alpha,
            sprt.beta
        );
        println!(
            "boards by wins 0..4 {:?}   LLR {:.3} in [{low:.3}, {high:.3}]",
            run.tally,
            sprt.llr(&run.tally)
        );
        println!(
            "{}",
            match verdict {
                Verdict::AcceptH1 => "H1 accepted: the candidate passes",
                Verdict::AcceptH0 => "H0 accepted: the candidate fails",
                Verdict::Continue => "undecided at the board limit",
            }
        );
        println!("estimates after an early stop are biased towards the accepted side");
    }
    Ok(())
}

fn cmd_agent(args: &[String]) -> Result<ExitCode, String> {
    let flags = Flags::parse(args, &["--policy"])?;
    let name = flags.get("--policy").unwrap_or("weighted");
    let kind = BuiltinKind::parse(name)
        .ok_or_else(|| format!("unknown policy {name:?}: random, weighted"))?;
    let mut session = AgentSession::new(format!("catan-rust-{name}"), move |seed| kind.build(seed));
    osp::serve(
        &mut session,
        std::io::stdin().lock(),
        std::io::stdout().lock(),
    )
    .map_err(|e| format!("agent: {e}"))?;
    Ok(ExitCode::SUCCESS)
}

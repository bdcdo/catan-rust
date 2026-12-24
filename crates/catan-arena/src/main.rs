use std::io::Write;
use std::process::ExitCode;
use std::time::Duration;

use catan_arena::board::BENCHMARK_PORTS;
use catan_arena::compare;
use catan_arena::duel::{self, Config, Run, Summary};
use catan_arena::game::{GameOptions, GameRecord};
use catan_arena::osp::{self, AgentSession};
use catan_arena::policy::AgentSpec;
use catan_arena::runner::Settings;
use catan_arena::sprt::{Sprt, Verdict, win_probability};
use catan_bots::{BotSpec, Seated};
use catan_core::PortLayout;

const USAGE: &str = "usage: catan-arena <command> [options]

commands:
  duel    play a fixed number of boards and report
  sprt    play until the sequential test decides
  compare four different players, every board in all 24 seating orders
  agent   play as an Open Seat Agent on stdin/stdout

duel and sprt:
  --candidate AGENT   BOT | osp:<command>                 (required)
  --baseline AGENT    fills the other three seats         (default random)
  --seed N            run seed                            (default 1)
  --ports LAYOUT      classic | shifted harbors           (default classic;
                      the benchmark protocol uses classic)
  --boards N          boards, four games each  (duel: 250; sprt: at most 20000)
  --threads N         default: all cores, or 1 with an osp: agent or time_ms
  --turn-limit N      player turns before a draw          (default 1000)
  --decide-ms N       time per decision of an osp: agent  (default 10000)
  --out FILE          one JSON line per game
compare:
  --player AGENT      given four times; the first is the reference
  --seed, --ports, --boards (default 50), --threads, --turn-limit,
  --decide-ms, --out
sprt:
  --elo0 X --elo1 X   hypotheses                          (default 0 and 30)
  --alpha X --beta X  error rates                         (default 0.05)
agent:
  --policy BOT        the bot that plays                  (default weighted)

BOT is a bot of catan-bots, optionally with its search budget after a colon,
as in mcts:iterations=200,c_puct=0.5:
  first | random | weighted | value
  alphabeta           depth=N or time_ms=N
  turn                top_k=N, max_depth=N, node_budget=N, worlds=N
  mcts                iterations=N or time_ms=N, c_puct=X
time_ms is wall-clock per decision: the same seed then need not give the same
games.

osp:<command> runs through sh. In a chain, write exec before the agent.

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
        "compare" => cmd_compare(rest),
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
            if name != "--player" && out.iter().any(|f| f.0 == *name) {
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

    fn all(&self, name: &str) -> impl Iterator<Item = &str> {
        let matching = self.0.iter().filter(move |f| f.0 == name);
        matching.map(|f| f.1.as_str())
    }

    fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.get(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("{name}: cannot read {v:?}")),
        }
    }
}

/// The options of every kind of run.
const RUN_FLAGS: [&str; 7] = [
    "--seed",
    "--ports",
    "--boards",
    "--threads",
    "--turn-limit",
    "--decide-ms",
    "--out",
];

fn cmd_match(args: &[String], sequential: bool) -> Result<ExitCode, String> {
    let mut known = vec!["--candidate", "--baseline"];
    known.extend(RUN_FLAGS);
    if sequential {
        known.extend(["--elo0", "--elo1", "--alpha", "--beta"]);
    }
    let flags = Flags::parse(args, &known)?;
    let candidate = AgentSpec::parse(flags.get("--candidate").ok_or("--candidate is required")?)?;
    let baseline = AgentSpec::parse(flags.get("--baseline").unwrap_or("random"))?;
    let boards = if sequential { 20_000 } else { 250 };
    let config = Config {
        settings: settings(&flags, &[&candidate, &baseline], boards)?,
        candidate,
        baseline,
    };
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
    let mut out = open_out(&flags)?;

    let mut last = std::time::Instant::now();
    let run = duel::run(&config, sprt, |run| {
        let board = run.boards.last().expect("a board was just played");
        write_out(&mut out, duel::game_lines(&config, board))?;
        if last.elapsed() >= Duration::from_secs(10) {
            last = std::time::Instant::now();
            let llr = sprt.map(|s| format!(", llr {:.2}", s.llr(&run.tally)));
            eprintln!(
                "{} boards, wins per board {:?}{}",
                run.boards.len(),
                run.tally,
                llr.unwrap_or_default()
            );
        }
        Ok(())
    })?;

    report(&config, &run, sprt)?;
    Ok(match run.verdict {
        None | Some(Verdict::AcceptH1) => ExitCode::SUCCESS,
        Some(Verdict::AcceptH0) => ExitCode::from(1),
        Some(Verdict::Continue) => ExitCode::from(2),
    })
}

fn settings(flags: &Flags, agents: &[&AgentSpec], boards: u64) -> Result<Settings, String> {
    // Agents sharing cores distort each other's time budgets.
    let timed = |a: &&AgentSpec| matches!(a, AgentSpec::Osp(_)) || a.wall_clock();
    let cores = if agents.iter().any(timed) {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    };
    let settings = Settings {
        seed: flags.number("--seed", 1)?,
        boards: flags.number("--boards", boards)?,
        threads: flags.number("--threads", cores)?,
        ports: flags
            .get("--ports")
            .map_or(Ok(BENCHMARK_PORTS), str::parse)?,
        game: GameOptions {
            turn_limit: flags.number("--turn-limit", GameOptions::default().turn_limit)?,
            decide: Duration::from_millis(flags.number("--decide-ms", 10_000)?),
        },
    };
    if settings.boards == 0 || settings.boards > 10_000_000 || settings.threads == 0 {
        return Err("--boards must be 1 to 10000000 and --threads at least 1".into());
    }
    Ok(settings)
}

type Out = Option<std::io::BufWriter<std::fs::File>>;

/// Open the file before playing, not after hours of it.
fn open_out(flags: &Flags) -> Result<Out, String> {
    match flags.get("--out") {
        Some(path) => {
            let file = std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?;
            Ok(Some(std::io::BufWriter::new(file)))
        }
        None => Ok(None),
    }
}

/// Flushed board by board: a run that is interrupted keeps what it played.
fn write_out(out: &mut Out, lines: Vec<serde_json::Value>) -> Result<(), String> {
    if let Some(out) = out.as_mut() {
        for line in lines {
            writeln!(out, "{line}").map_err(|e| format!("--out: {e}"))?;
        }
        out.flush().map_err(|e| format!("--out: {e}"))?;
    }
    Ok(())
}

fn cmd_compare(args: &[String]) -> Result<ExitCode, String> {
    let mut known = vec!["--player"];
    known.extend(RUN_FLAGS);
    let flags = Flags::parse(args, &known)?;
    let players: Vec<AgentSpec> = flags
        .all("--player")
        .map(AgentSpec::parse)
        .collect::<Result<_, _>>()?;
    let players: [AgentSpec; 4] = players
        .try_into()
        .map_err(|_| "compare takes --player four times")?;
    let config = compare::Config {
        settings: settings(&flags, &players.each_ref(), 50)?,
        players,
    };
    let mut out = open_out(&flags)?;

    let mut last = std::time::Instant::now();
    let boards = compare::run(&config, |boards| {
        let board = boards.last().expect("a board was just played");
        write_out(&mut out, compare::game_lines(&config, board))?;
        if last.elapsed() >= Duration::from_secs(10) {
            last = std::time::Instant::now();
            eprintln!("{} boards", boards.len());
        }
        Ok(())
    })?;

    let s = compare::summarize(&boards, config.settings.seed);
    let percent = |x: f64| format!("{:.1}%", x * 100.0);
    let points = |x: f64| format!("{:+.1}", x * 100.0);
    println!(
        "seed {}, {} boards x 24 seatings = {} games, {} cut at the turn limit",
        config.settings.seed, s.boards, s.games, s.truncated
    );
    warn_ports(config.settings.ports);
    warn_wall_clock(&config.players);
    warn_open_hand(boards.iter().flat_map(|b| &b.games));
    println!("intervals are 95%, resampling boards; differences are against player A");
    for ((name, player), label) in config.players.iter().zip(&s.players).zip("ABCD".chars()) {
        println!("\n{label}  {name}");
        println!(
            "   win rate   {}  [{}, {}]",
            percent(player.win_rate),
            percent(player.win_interval.low),
            percent(player.win_interval.high)
        );
        if label != 'A' {
            println!(
                "   minus A    {}  [{}, {}] points",
                points(player.versus_first),
                points(player.versus_first_interval.low),
                points(player.versus_first_interval.high)
            );
            println!(
                "   rating     {:+.1}  [{:+.1}, {:+.1}]  (A = 0)",
                player.rating, player.rating_interval.low, player.rating_interval.high
            );
        }
        println!(
            "   places     {}   mean VP {:.2}   forfeits {}",
            player.placements.map(percent).join("  "),
            player.mean_vp,
            player.forfeits
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn warn_ports(ports: PortLayout) {
    if ports != BENCHMARK_PORTS {
        println!(
            "PORTS {}: these are not the benchmark protocol's boards",
            ports.name()
        );
    }
}

fn warn_wall_clock<'a>(agents: impl IntoIterator<Item = &'a AgentSpec>) {
    if agents.into_iter().any(AgentSpec::wall_clock) {
        println!(
            "WALL CLOCK: a bot searches against time_ms; this seed need not replay these games"
        );
    }
}

fn warn_open_hand<'a>(mut games: impl Iterator<Item = &'a GameRecord>) {
    if games.any(|g| g.open_hand.contains(&true)) {
        println!("OPEN HAND: an agent was shown every hand; no track takes this result");
    }
}

fn report(config: &Config, run: &Run, sprt: Option<Sprt>) -> Result<(), String> {
    let s: Summary = duel::summarize(run, config.settings.seed)
        .ok_or("every board was dropped: nothing to report")?;
    let percent = |x: f64| format!("{:.1}%", x * 100.0);
    println!(
        "candidate {}  vs  3x {}   (seed {}, {} boards, {} games)",
        config.candidate, config.baseline, config.settings.seed, s.boards, s.games
    );
    println!(
        "dropped boards {}, candidate forfeits {}, games cut at the turn limit {}",
        s.dropped_boards, s.forfeits, s.truncated
    );
    warn_ports(config.settings.ports);
    warn_wall_clock([&config.candidate, &config.baseline]);
    warn_open_hand(run.boards.iter().flat_map(|b| &b.games));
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
    let spec: BotSpec = name.parse()?;
    if spec.wall_clock() {
        eprintln!("{name} searches against a clock: a seed need not replay its games");
    }
    let mut session = AgentSession::new(format!("catan-rust-{name}"), move |seed| {
        Seated(spec.build(seed))
    });
    osp::serve(
        &mut session,
        std::io::stdin().lock(),
        std::io::stdout().lock(),
    )
    .map_err(|e| format!("agent: {e}"))?;
    Ok(ExitCode::SUCCESS)
}

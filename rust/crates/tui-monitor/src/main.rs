use std::io::{self, Stdout};
use std::path::PathBuf;
use std::time::Duration;

use chrono::NaiveDate;
use clap::Parser;
use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

use sim_engine::SimConfig;
use tui_monitor::data::DEFAULT_V1_0_0_IN_SAMPLE_CUTOFF;
use tui_monitor::{load_monitor_snapshot, ui, AppAction, AppState, MonitorDataConfig};

#[derive(Debug, Parser)]
#[command(
    name = "tui-monitor",
    about = "Catppuccin Latte terminal monitor for NVDA Quant Engine (ADR-004 / ADR-007)"
)]
struct Cli {
    /// Path to versioned feature Parquet snapshot.
    #[arg(
        long,
        default_value = "artifacts/snapshots/features_v1.0_2026-12.parquet"
    )]
    snapshot_path: PathBuf,

    /// Directory containing `model.onnx` and `manifest.json`.
    #[arg(long, default_value = "artifacts/models/v1.0")]
    model_dir: PathBuf,

    /// Optional auxiliary CSV with NVDA OHLCV (`timestamp,open,high,low,close,volume,adj_close`).
    #[arg(long)]
    ohlcv_path: Option<PathBuf>,

    /// Optional PostgreSQL/TimescaleDB URL override (otherwise loaded from `.env` / `DATABASE_URL`).
    #[arg(long)]
    database_url: Option<String>,

    /// Inclusive start date (`YYYY-MM-DD`) for the displayed simulation window.
    #[arg(long)]
    start_date: Option<NaiveDate>,

    /// Inclusive end date (`YYYY-MM-DD`) for the displayed simulation window.
    #[arg(long)]
    end_date: Option<NaiveDate>,

    /// Known in-sample training cutoff (`YYYY-MM-DD`) for audit transparency.
    #[arg(long, default_value = DEFAULT_V1_0_0_IN_SAMPLE_CUTOFF)]
    in_sample_cutoff: NaiveDate,

    /// Rolling sample size for recent KS/PSI drift monitoring on the Signals tab (0 = disabled).
    #[arg(long, default_value_t = 60)]
    drift_window: usize,

    /// Maximum `pipeline_audit_log` rows to fetch from TimescaleDB.
    #[arg(long, default_value_t = 50)]
    audit_limit: i64,

    /// TimescaleDB connection timeout in seconds before falling back to offline status.
    #[arg(long, default_value_t = 3)]
    db_timeout_secs: u64,

    /// Starting cash capital in USD for Paper Trading simulation.
    #[arg(long, default_value_t = 100_000.0)]
    initial_capital: f64,

    /// Commission in basis points per trade notional.
    #[arg(long, default_value_t = 5.0)]
    commission_bps: f64,

    /// Slippage in basis points applied adversely to fills.
    #[arg(long, default_value_t = 5.0)]
    slippage_bps: f64,

    /// Target annualized volatility for Volatility Targeting.
    #[arg(long, default_value_t = 0.25)]
    target_annual_vol: f64,

    /// Stop-loss percentage below entry price.
    #[arg(long, default_value_t = 0.08)]
    stop_loss_pct: f64,

    /// Enable trailing stop-loss anchored to high-water mark.
    #[arg(long, default_value_t = false)]
    trailing_stop: bool,
}

/// RAII guard ensuring raw mode and alternate screen are always restored on drop.
struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        install_panic_hook();
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(err) = execute!(stdout, EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(err);
        }
        let backend = CrosstermBackend::new(stdout);
        match Terminal::new(backend) {
            Ok(mut terminal) => {
                terminal.clear()?;
                Ok(Self { terminal })
            }
            Err(err) => {
                let _ = restore_terminal_state();
                Err(err)
            }
        }
    }

    fn terminal_mut(&mut self) -> &mut Terminal<CrosstermBackend<Stdout>> {
        &mut self.terminal
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

fn restore_terminal_state() -> io::Result<()> {
    disable_raw_mode()?;
    execute!(io::stdout(), LeaveAlternateScreen)?;
    Ok(())
}

fn install_panic_hook() {
    let original_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        let _ = restore_terminal_state();
        original_hook(panic_info);
    }));
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    let sim_config = SimConfig {
        initial_capital: cli.initial_capital,
        commission_bps: cli.commission_bps,
        slippage_bps: cli.slippage_bps,
        target_annual_vol: cli.target_annual_vol,
        stop_loss_pct: cli.stop_loss_pct,
        trailing_stop: cli.trailing_stop,
        ..SimConfig::default()
    };

    let data_config = MonitorDataConfig {
        snapshot_path: cli.snapshot_path,
        model_dir: cli.model_dir,
        ohlcv_path: cli.ohlcv_path,
        database_url: cli.database_url,
        start_date: cli.start_date,
        end_date: cli.end_date,
        in_sample_cutoff: cli.in_sample_cutoff,
        drift_window: cli.drift_window,
        audit_limit: cli.audit_limit,
        db_connect_timeout_secs: cli.db_timeout_secs,
        sim_config,
    };

    let initial_snapshot = load_monitor_snapshot(&data_config).await;
    let mut app = AppState::new(initial_snapshot);

    let mut guard = TerminalGuard::enter()?;
    run_event_loop(guard.terminal_mut(), &mut app, &data_config).await?;
    Ok(())
}

async fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    app: &mut AppState,
    data_config: &MonitorDataConfig,
) -> io::Result<()> {
    let tick_rate = Duration::from_millis(150);

    loop {
        terminal.draw(|frame| ui::render(frame, app))?;

        if app.should_quit {
            break;
        }

        if event::poll(tick_rate)? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                match app.handle_key(key) {
                    AppAction::Quit => break,
                    AppAction::Reload => {
                        terminal.draw(|frame| ui::render(frame, app))?;
                        let refreshed = load_monitor_snapshot(data_config).await;
                        app.update_snapshot(refreshed);
                    }
                    AppAction::None => {}
                }
            }
        }
    }

    Ok(())
}

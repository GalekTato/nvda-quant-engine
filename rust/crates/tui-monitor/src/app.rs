use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::data::MonitorSnapshot;

/// Top-level views available in `tui-monitor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveTab {
    Overview,
    SignalsAndDrift,
    PortfolioAndAudit,
}

impl ActiveTab {
    pub const ALL: [ActiveTab; 3] = [
        ActiveTab::Overview,
        ActiveTab::SignalsAndDrift,
        ActiveTab::PortfolioAndAudit,
    ];

    pub fn index(self) -> usize {
        match self {
            Self::Overview => 0,
            Self::SignalsAndDrift => 1,
            Self::PortfolioAndAudit => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Overview => "1:Resumen",
            Self::SignalsAndDrift => "2:Señales & Drift",
            Self::PortfolioAndAudit => "3:Portafolio & Auditoría",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Overview => Self::SignalsAndDrift,
            Self::SignalsAndDrift => Self::PortfolioAndAudit,
            Self::PortfolioAndAudit => Self::Overview,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::Overview => Self::PortfolioAndAudit,
            Self::SignalsAndDrift => Self::Overview,
            Self::PortfolioAndAudit => Self::SignalsAndDrift,
        }
    }
}

/// High-level action returned by `AppState::handle_key`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppAction {
    None,
    Quit,
    Reload,
}

/// Mutable UI state of the terminal monitor.
#[derive(Debug, Clone)]
pub struct AppState {
    pub snapshot: MonitorSnapshot,
    pub active_tab: ActiveTab,
    pub should_quit: bool,
    pub status_message: Option<String>,
    pub drift_scroll: usize,
    pub audit_scroll: usize,
    pub trade_scroll: usize,
}

impl AppState {
    pub fn new(snapshot: MonitorSnapshot) -> Self {
        Self {
            snapshot,
            active_tab: ActiveTab::Overview,
            should_quit: false,
            status_message: None,
            drift_scroll: 0,
            audit_scroll: 0,
            trade_scroll: 0,
        }
    }

    pub fn update_snapshot(&mut self, snapshot: MonitorSnapshot) {
        self.snapshot = snapshot;
        self.drift_scroll = 0;
        self.audit_scroll = 0;
        self.trade_scroll = 0;
        self.status_message = Some(format!(
            "Actualizado {}",
            self.snapshot.loaded_at.format("%H:%M:%S UTC")
        ));
    }

    pub fn set_status(&mut self, msg: impl Into<String>) {
        self.status_message = Some(msg.into());
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> AppAction {
        if key.modifiers.contains(KeyModifiers::CONTROL) && matches!(key.code, KeyCode::Char('c')) {
            self.should_quit = true;
            return AppAction::Quit;
        }

        match key.code {
            KeyCode::Char('q') | KeyCode::Char('Q') | KeyCode::Esc => {
                self.should_quit = true;
                AppAction::Quit
            }
            KeyCode::Tab | KeyCode::Right => {
                self.active_tab = self.active_tab.next();
                AppAction::None
            }
            KeyCode::BackTab | KeyCode::Left => {
                self.active_tab = self.active_tab.prev();
                AppAction::None
            }
            KeyCode::Char('1') => {
                self.active_tab = ActiveTab::Overview;
                AppAction::None
            }
            KeyCode::Char('2') => {
                self.active_tab = ActiveTab::SignalsAndDrift;
                AppAction::None
            }
            KeyCode::Char('3') => {
                self.active_tab = ActiveTab::PortfolioAndAudit;
                AppAction::None
            }
            KeyCode::Char('r') | KeyCode::Char('R') => {
                self.status_message = Some("Recargando datos...".to_string());
                AppAction::Reload
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.scroll_down();
                AppAction::None
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.scroll_up();
                AppAction::None
            }
            KeyCode::Home | KeyCode::Char('g') => {
                self.reset_scroll();
                AppAction::None
            }
            _ => AppAction::None,
        }
    }

    fn scroll_down(&mut self) {
        match self.active_tab {
            ActiveTab::Overview => {
                let max_audit = self.snapshot.audit_logs.len().saturating_sub(1);
                if self.audit_scroll < max_audit {
                    self.audit_scroll += 1;
                }
            }
            ActiveTab::SignalsAndDrift => {
                let max_drift = self
                    .snapshot
                    .signal
                    .as_ref()
                    .and_then(|s| s.drift_report.as_ref())
                    .map(|r| r.features.len().saturating_sub(1))
                    .unwrap_or(0);
                if self.drift_scroll < max_drift {
                    self.drift_scroll += 1;
                }
            }
            ActiveTab::PortfolioAndAudit => {
                let max_audit = self.snapshot.audit_logs.len().saturating_sub(1);
                if self.audit_scroll < max_audit {
                    self.audit_scroll += 1;
                }
                let max_trades = self
                    .snapshot
                    .portfolio
                    .as_ref()
                    .map(|p| p.strategy.trades.len().saturating_sub(1))
                    .unwrap_or(0);
                if self.trade_scroll < max_trades {
                    self.trade_scroll += 1;
                }
            }
        }
    }

    fn scroll_up(&mut self) {
        match self.active_tab {
            ActiveTab::Overview => {
                self.audit_scroll = self.audit_scroll.saturating_sub(1);
            }
            ActiveTab::SignalsAndDrift => {
                self.drift_scroll = self.drift_scroll.saturating_sub(1);
            }
            ActiveTab::PortfolioAndAudit => {
                self.audit_scroll = self.audit_scroll.saturating_sub(1);
                self.trade_scroll = self.trade_scroll.saturating_sub(1);
            }
        }
    }

    fn reset_scroll(&mut self) {
        self.drift_scroll = 0;
        self.audit_scroll = 0;
        self.trade_scroll = 0;
    }
}

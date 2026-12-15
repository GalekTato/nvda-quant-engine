use ratatui::style::{Color, Modifier, Style};

use inference_runtime::CircuitBreakerStatus;

/// Official Catppuccin Latte color palette using explicit `Color::Rgb` values.
pub const BASE: Color = Color::Rgb(0xef, 0xf1, 0xf5);
pub const MANTLE: Color = Color::Rgb(0xe6, 0xe9, 0xef);
pub const CRUST: Color = Color::Rgb(0xdc, 0xe0, 0xe8);
pub const SURFACE0: Color = Color::Rgb(0xcc, 0xd0, 0xda);
pub const SURFACE1: Color = Color::Rgb(0xbc, 0xc0, 0xcc);
pub const TEXT: Color = Color::Rgb(0x4c, 0x4f, 0x69);
pub const SUBTEXT0: Color = Color::Rgb(0x6c, 0x6f, 0x85);

pub const GREEN: Color = Color::Rgb(0x40, 0xa0, 0x2b);
pub const YELLOW: Color = Color::Rgb(0xdf, 0x8e, 0x1d);
pub const PEACH: Color = Color::Rgb(0xfe, 0x64, 0x0b);
pub const RED: Color = Color::Rgb(0xd2, 0x0f, 0x39);
pub const BLUE: Color = Color::Rgb(0x1e, 0x66, 0xf5);
pub const SAPPHIRE: Color = Color::Rgb(0x20, 0x9f, 0xb5);
pub const LAVENDER: Color = Color::Rgb(0x72, 0x87, 0xfd);

pub fn base_style() -> Style {
    Style::default().fg(TEXT).bg(BASE)
}

pub fn mantle_style() -> Style {
    Style::default().fg(TEXT).bg(MANTLE)
}

pub fn panel_style() -> Style {
    Style::default().fg(TEXT).bg(BASE)
}

pub fn border_style() -> Style {
    Style::default().fg(SURFACE1).bg(BASE)
}

pub fn active_border_style() -> Style {
    Style::default().fg(BLUE).bg(BASE)
}

pub fn title_style() -> Style {
    Style::default()
        .fg(BLUE)
        .bg(BASE)
        .add_modifier(Modifier::BOLD)
}

pub fn header_title_style() -> Style {
    Style::default()
        .fg(BLUE)
        .bg(MANTLE)
        .add_modifier(Modifier::BOLD)
}

pub fn muted_style() -> Style {
    Style::default().fg(SUBTEXT0).bg(BASE)
}

pub fn footer_style() -> Style {
    Style::default().fg(SUBTEXT0).bg(MANTLE)
}

pub fn table_header_style() -> Style {
    Style::default()
        .fg(TEXT)
        .bg(SURFACE0)
        .add_modifier(Modifier::BOLD)
}

pub fn active_tab_style() -> Style {
    Style::default()
        .fg(BASE)
        .bg(BLUE)
        .add_modifier(Modifier::BOLD)
}

pub fn inactive_tab_style() -> Style {
    Style::default().fg(SUBTEXT0).bg(SURFACE0)
}

pub fn positive_style() -> Style {
    Style::default().fg(GREEN).bg(BASE)
}

pub fn warning_style() -> Style {
    Style::default().fg(YELLOW).bg(BASE)
}

pub fn drift_alert_style() -> Style {
    Style::default()
        .fg(PEACH)
        .bg(BASE)
        .add_modifier(Modifier::BOLD)
}

pub fn negative_style() -> Style {
    Style::default().fg(RED).bg(BASE)
}

pub fn strategy_style() -> Style {
    Style::default().fg(BLUE).bg(BASE)
}

pub fn benchmark_style() -> Style {
    Style::default().fg(LAVENDER).bg(BASE)
}

pub fn breaker_badge_style(status: CircuitBreakerStatus) -> Style {
    match status {
        CircuitBreakerStatus::Healthy => Style::default()
            .fg(BASE)
            .bg(GREEN)
            .add_modifier(Modifier::BOLD),
        CircuitBreakerStatus::Warning => Style::default()
            .fg(BASE)
            .bg(YELLOW)
            .add_modifier(Modifier::BOLD),
        CircuitBreakerStatus::Tripped => Style::default()
            .fg(BASE)
            .bg(RED)
            .add_modifier(Modifier::BOLD),
    }
}

pub fn breaker_text_style(status: CircuitBreakerStatus) -> Style {
    match status {
        CircuitBreakerStatus::Healthy => positive_style().add_modifier(Modifier::BOLD),
        CircuitBreakerStatus::Warning => drift_alert_style(),
        CircuitBreakerStatus::Tripped => negative_style().add_modifier(Modifier::BOLD),
    }
}

pub fn audit_status_style(status: &str) -> Style {
    match status.to_ascii_lowercase().as_str() {
        "success" => positive_style().add_modifier(Modifier::BOLD),
        "warning" => warning_style().add_modifier(Modifier::BOLD),
        "failed" => negative_style().add_modifier(Modifier::BOLD),
        "started" => Style::default().fg(SAPPHIRE).bg(BASE),
        _ => muted_style(),
    }
}

pub fn signed_value_style(value: f64) -> Style {
    if value > 1e-12 {
        positive_style()
    } else if value < -1e-12 {
        negative_style()
    } else {
        base_style()
    }
}

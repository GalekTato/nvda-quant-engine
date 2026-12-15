use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Axis, Block, Borders, Cell, Chart, Dataset, GraphType, Paragraph, Row, Table, Wrap,
};
use ratatui::Frame;

use inference_runtime::{BreakerReason, CircuitBreakerStatus, FeatureDriftMetrics};
use sim_engine::{EquityPoint, PerformanceMetrics, TradeReason, TradeSide};

use crate::app::{ActiveTab, AppState};
use crate::data::{DailySignalSnapshot, DbHealthStatus, PortfolioSnapshot};
use crate::theme;

const MAX_CHART_POINTS: usize = 240;

/// Renders the full Catppuccin Latte TUI frame.
pub fn render(frame: &mut Frame, app: &AppState) {
    let area = frame.area();
    // Explicitly paint the full background with Catppuccin Latte Base (#eff1f5).
    frame.render_widget(Block::default().style(theme::base_style()), area);

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(2),
        ])
        .split(area);

    render_header(frame, root[0], app);

    match app.active_tab {
        ActiveTab::Overview => render_overview(frame, root[1], app),
        ActiveTab::SignalsAndDrift => render_signals_and_drift(frame, root[1], app),
        ActiveTab::PortfolioAndAudit => render_portfolio_and_audit(frame, root[1], app),
    }

    render_footer(frame, root[2], app);
}

fn render_header(frame: &mut Frame, area: Rect, app: &AppState) {
    frame.render_widget(Block::default().style(theme::mantle_style()), area);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1), Constraint::Length(1)])
        .split(area);

    let db_badge_style = match app.snapshot.db_status {
        DbHealthStatus::Connected => Style::default()
            .fg(theme::BASE)
            .bg(theme::GREEN)
            .add_modifier(Modifier::BOLD),
        DbHealthStatus::Unavailable(_) => Style::default()
            .fg(theme::BASE)
            .bg(theme::RED)
            .add_modifier(Modifier::BOLD),
        DbHealthStatus::NotConfigured => Style::default()
            .fg(theme::BASE)
            .bg(theme::YELLOW)
            .add_modifier(Modifier::BOLD),
    };

    let cb_status = app.snapshot.breaker_status();
    let cb_label = match cb_status {
        CircuitBreakerStatus::Healthy => " CB: HEALTHY ",
        CircuitBreakerStatus::Warning => " CB: WARNING ",
        CircuitBreakerStatus::Tripped => " CB: TRIPPED ",
    };

    let top_line = Line::from(vec![
        Span::styled(" NVDA QUANT ENGINE ", theme::header_title_style()),
        Span::styled("│ ", theme::footer_style()),
        Span::styled(
            format!(
                "Model {} (FS {}, W={}) ",
                app.snapshot.model_version,
                app.snapshot.feature_set_version,
                app.snapshot.window_size
            ),
            theme::mantle_style(),
        ),
        Span::styled("│ ", theme::footer_style()),
        Span::styled(
            format!(" DB: {} ", app.snapshot.db_status.label()),
            db_badge_style,
        ),
        Span::styled(" ", theme::mantle_style()),
        Span::styled(cb_label, theme::breaker_badge_style(cb_status)),
    ]);

    frame.render_widget(
        Paragraph::new(top_line).style(theme::mantle_style()),
        rows[0],
    );

    let mut tab_spans = Vec::with_capacity(ActiveTab::ALL.len() * 2 + 1);
    tab_spans.push(Span::styled(" ", theme::mantle_style()));
    for tab in ActiveTab::ALL {
        let style = if tab == app.active_tab {
            theme::active_tab_style()
        } else {
            theme::inactive_tab_style()
        };
        tab_spans.push(Span::styled(format!(" {} ", tab.label()), style));
        tab_spans.push(Span::styled(" ", theme::mantle_style()));
    }
    frame.render_widget(
        Paragraph::new(Line::from(tab_spans)).style(theme::mantle_style()),
        rows[1],
    );

    let divider = "─".repeat(area.width as usize);
    frame.render_widget(
        Paragraph::new(divider).style(Style::default().fg(theme::SURFACE1).bg(theme::MANTLE)),
        rows[2],
    );
}

fn render_footer(frame: &mut Frame, area: Rect, app: &AppState) {
    frame.render_widget(Block::default().style(theme::mantle_style()), area);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1)])
        .split(area);

    let divider = "─".repeat(area.width as usize);
    frame.render_widget(
        Paragraph::new(divider).style(Style::default().fg(theme::SURFACE1).bg(theme::MANTLE)),
        rows[0],
    );

    let status_text = app
        .status_message
        .as_deref()
        .unwrap_or("Listo");
    let refreshed = app.snapshot.loaded_at.format("%Y-%m-%d %H:%M:%S UTC");

    let footer_line = Line::from(vec![
        Span::styled(
            " [q/Esc] Salir  [Tab/1-3] Vista  [j/k] Scroll  [r] Recargar ",
            Style::default()
                .fg(theme::TEXT)
                .bg(theme::MANTLE)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("│ ", theme::footer_style()),
        Span::styled(format!("{status_text} ({refreshed})"), theme::footer_style()),
    ]);

    frame.render_widget(
        Paragraph::new(footer_line).style(theme::mantle_style()),
        rows[1],
    );
}

fn render_overview(frame: &mut Frame, area: Rect, app: &AppState) {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(44), Constraint::Percentage(56)])
        .split(area);

    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(vertical[0]);

    let bottom = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
        .split(vertical[1]);

    render_pipeline_health_panel(frame, top[0], app);
    render_daily_signal_panel(frame, top[1], app);
    render_equity_chart_panel(frame, bottom[0], app.snapshot.portfolio.as_ref());
    render_metrics_comparison_panel(frame, bottom[1], app.snapshot.portfolio.as_ref());
}

fn render_signals_and_drift(frame: &mut Frame, area: Rect, app: &AppState) {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(12), Constraint::Min(8)])
        .split(area);

    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
        .split(vertical[0]);

    render_daily_signal_panel(frame, top[0], app);
    render_breaker_reasons_panel(frame, top[1], app.snapshot.signal.as_ref());
    render_drift_table_panel(frame, vertical[1], app.snapshot.signal.as_ref(), app.drift_scroll);
}

fn render_portfolio_and_audit(frame: &mut Frame, area: Rect, app: &AppState) {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);

    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
        .split(vertical[0]);

    let bottom = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
        .split(vertical[1]);

    render_equity_chart_panel(frame, top[0], app.snapshot.portfolio.as_ref());
    render_metrics_comparison_panel(frame, top[1], app.snapshot.portfolio.as_ref());
    render_recent_trades_panel(frame, bottom[0], app.snapshot.portfolio.as_ref(), app.trade_scroll);
    render_pipeline_health_panel(frame, bottom[1], app);
}

fn panel_block(title: &str) -> Block<'_> {
    Block::default()
        .title(Span::styled(format!(" {title} "), theme::title_style()))
        .borders(Borders::ALL)
        .border_style(theme::border_style())
        .style(theme::panel_style())
}

fn render_pipeline_health_panel(frame: &mut Frame, area: Rect, app: &AppState) {
    let block = panel_block("Salud del Pipeline (pipeline_audit_log)");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let header_height = if app.snapshot.db_status.is_connected() {
        1
    } else {
        2
    };
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(header_height), Constraint::Min(3)])
        .split(inner);

    let total_logs = app.snapshot.audit_logs.len();
    let skip = app.audit_scroll.min(total_logs.saturating_sub(1));
    let visible_capacity = usize::from(sections[1].height.saturating_sub(1)).max(1);
    let visible_count = total_logs.saturating_sub(skip).min(visible_capacity);

    let db_line = match &app.snapshot.db_status {
        DbHealthStatus::Connected => {
            let count_label = if total_logs == 0 {
                "  (0 registros)".to_string()
            } else if visible_count < total_logs || skip > 0 {
                format!(
                    "  ({}-{} de {} registros)",
                    skip + 1,
                    skip + visible_count,
                    total_logs
                )
            } else {
                format!("  ({total_logs} registros recientes)")
            };
            Line::from(vec![
                Span::styled("TimescaleDB: ", theme::muted_style()),
                Span::styled(
                    "CONNECTED",
                    theme::positive_style().add_modifier(Modifier::BOLD),
                ),
                Span::styled(count_label, theme::muted_style()),
            ])
        }
        DbHealthStatus::Unavailable(reason) => Line::from(vec![
            Span::styled("TimescaleDB: ", theme::muted_style()),
            Span::styled(
                "OFFLINE",
                theme::negative_style().add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" — {reason}"), theme::muted_style()),
        ]),
        DbHealthStatus::NotConfigured => Line::from(vec![
            Span::styled("TimescaleDB: ", theme::muted_style()),
            Span::styled(
                "NO CONFIGURADA",
                theme::warning_style().add_modifier(Modifier::BOLD),
            ),
            Span::styled(" — define DATABASE_URL o .env", theme::muted_style()),
        ]),
    };

    frame.render_widget(
        Paragraph::new(db_line)
            .style(theme::base_style())
            .wrap(Wrap { trim: true }),
        sections[0],
    );

    if app.snapshot.audit_logs.is_empty() {
        let mut lines = vec![Line::from(Span::styled(
            "Sin registros de auditoría disponibles.",
            theme::muted_style(),
        ))];
        for notice in app.snapshot.notices.iter().take(3) {
            lines.push(Line::from(Span::styled(
                format!("• {notice}"),
                theme::warning_style(),
            )));
        }
        frame.render_widget(
            Paragraph::new(lines)
                .style(theme::base_style())
                .wrap(Wrap { trim: true }),
            sections[1],
        );
        return;
    }

    let header = Row::new(["Módulo", "Estado", "Filas", "Anom.", "Inicio UTC"])
        .style(theme::table_header_style());

    let rows: Vec<Row> = app
        .snapshot
        .audit_logs
        .iter()
        .skip(skip)
        .take(visible_capacity)
        .map(|entry| {
            let anom_style = if entry.anomalies_count > 0 || entry.missing_rows_count > 0 {
                theme::warning_style()
            } else {
                theme::base_style()
            };
            Row::new(vec![
                Cell::from(entry.module.clone()).style(theme::base_style()),
                Cell::from(entry.status.to_uppercase()).style(theme::audit_status_style(&entry.status)),
                Cell::from(entry.rows_processed.to_string()).style(theme::base_style()),
                Cell::from(entry.anomalies_count.to_string()).style(anom_style),
                Cell::from(entry.started_at.format("%m-%d %H:%M").to_string())
                    .style(theme::muted_style()),
            ])
        })
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Min(30),
            Constraint::Length(8),
            Constraint::Length(7),
            Constraint::Length(5),
            Constraint::Length(12),
        ],
    )
    .header(header)
    .style(theme::base_style());

    frame.render_widget(table, sections[1]);
}

fn render_daily_signal_panel(frame: &mut Frame, area: Rect, app: &AppState) {
    let block = panel_block("Señal Diaria (t+5) & Circuit Breaker");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let Some(sig) = &app.snapshot.signal else {
        let mut lines = vec![Line::from(Span::styled(
            "Inferencia no disponible (verifica modelo ONNX y snapshot Parquet).",
            theme::warning_style(),
        ))];
        for notice in app.snapshot.notices.iter().take(3) {
            lines.push(Line::from(Span::styled(
                format!("• {notice}"),
                theme::muted_style(),
            )));
        }
        frame.render_widget(
            Paragraph::new(lines)
                .style(theme::base_style())
                .wrap(Wrap { trim: true }),
            inner,
        );
        return;
    };

    let status = sig.guarded.verdict.status;
    let status_label = match status {
        CircuitBreakerStatus::Healthy => "HEALTHY (Ejecución permitida)",
        CircuitBreakerStatus::Warning => "WARNING (Drift moderado / alerta)",
        CircuitBreakerStatus::Tripped => "TRIPPED (Bloqueado → 100% Efectivo)",
    };

    let pred_opt = sig.guarded.prediction.or(sig.guarded.raw_prediction);
    let (dir_str, ret_str, vol_str, ret_val) = match pred_opt {
        Some(p) => (
            format!("{:.2}%", f64::from(p.dir_prob) * 100.0),
            format!("{:+.2}%", f64::from(p.ret_pred) * 100.0),
            format!("{:.2}%", f64::from(p.vol_pred) * 100.0),
            f64::from(p.ret_pred),
        ),
        None => ("N/A".into(), "N/A".into(), "N/A".into(), 0.0),
    };

    let close_str = sig
        .close_price
        .map(|p| format!("${p:.2}"))
        .unwrap_or_else(|| "N/A".to_string());

    let drift_summary = match &sig.drift_report {
        Some(r) => {
            let psi_style = if r.max_psi >= sig.breaker_config.psi_trip_threshold {
                theme::negative_style().add_modifier(Modifier::BOLD)
            } else if r.max_psi >= sig.breaker_config.psi_warning_threshold {
                theme::drift_alert_style()
            } else {
                theme::positive_style()
            };
            let ks_style = if r.max_ks >= sig.breaker_config.ks_trip_threshold {
                theme::negative_style().add_modifier(Modifier::BOLD)
            } else if r.max_ks >= sig.breaker_config.ks_warning_threshold {
                theme::drift_alert_style()
            } else {
                theme::positive_style()
            };
            Line::from(vec![
                Span::styled("Drift (N=", theme::muted_style()),
                Span::styled(format!("{}): ", r.sample_size), theme::muted_style()),
                Span::styled(format!("max PSI {:.3}", r.max_psi), psi_style),
                Span::styled("  │  ", theme::muted_style()),
                Span::styled(format!("max KS {:.3}", r.max_ks), ks_style),
            ])
        }
        None => Line::from(Span::styled(
            "Drift KS/PSI: deshabilitado (--drift-window 0)",
            theme::muted_style(),
        )),
    };

    let target_style = if sig.target_weight > 0.0 {
        theme::strategy_style().add_modifier(Modifier::BOLD)
    } else {
        theme::muted_style()
    };

    let lines = vec![
        Line::from(vec![
            Span::styled("Fecha señal: ", theme::muted_style()),
            Span::styled(
                sig.signal_date.format("%Y-%m-%d").to_string(),
                theme::base_style().add_modifier(Modifier::BOLD),
            ),
            Span::styled("   Close adj: ", theme::muted_style()),
            Span::styled(close_str, theme::base_style()),
        ]),
        Line::from(vec![
            Span::styled("Circuit Breaker: ", theme::muted_style()),
            Span::styled(status_label, theme::breaker_text_style(status)),
        ]),
        Line::from(vec![
            Span::styled("dir_prob: ", theme::muted_style()),
            Span::styled(dir_str, theme::strategy_style().add_modifier(Modifier::BOLD)),
            Span::styled("   ret_pred(5d): ", theme::muted_style()),
            Span::styled(ret_str, theme::signed_value_style(ret_val)),
            Span::styled("   vol_pred: ", theme::muted_style()),
            Span::styled(vol_str, theme::base_style()),
        ]),
        Line::from(vec![
            Span::styled("Peso Objetivo (t+1 open): ", theme::muted_style()),
            Span::styled(format!("{:.1}% NVDA", sig.target_weight * 100.0), target_style),
            Span::styled(
                format!(" / {:.1}% Efectivo", (1.0 - sig.target_weight) * 100.0),
                theme::muted_style(),
            ),
        ]),
        drift_summary,
        Line::from(vec![
            Span::styled("Alertas activas: ", theme::muted_style()),
            Span::styled(
                format!("{}", sig.guarded.verdict.reasons.len()),
                if sig.guarded.verdict.reasons.is_empty() {
                    theme::positive_style()
                } else {
                    theme::drift_alert_style()
                },
            ),
        ]),
    ];

    frame.render_widget(
        Paragraph::new(lines)
            .style(theme::base_style())
            .wrap(Wrap { trim: true }),
        inner,
    );
}

fn render_breaker_reasons_panel(
    frame: &mut Frame,
    area: Rect,
    signal: Option<&DailySignalSnapshot>,
) {
    let block = panel_block("Diagnóstico de Circuit Breaker");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let Some(sig) = signal else {
        frame.render_widget(
            Paragraph::new("Sin señal activa.").style(theme::muted_style()),
            inner,
        );
        return;
    };

    if sig.guarded.verdict.reasons.is_empty() {
        frame.render_widget(
            Paragraph::new(vec![
                Line::from(Span::styled(
                    "✓ Todas las validaciones de entrada, salida y drift están en rango.",
                    theme::positive_style().add_modifier(Modifier::BOLD),
                )),
                Line::from(Span::styled(
                    format!(
                        "Umbrales: PSI warn={:.2} / trip={:.2} │ KS warn={:.2} / trip={:.2}",
                        sig.breaker_config.psi_warning_threshold,
                        sig.breaker_config.psi_trip_threshold,
                        sig.breaker_config.ks_warning_threshold,
                        sig.breaker_config.ks_trip_threshold,
                    ),
                    theme::muted_style(),
                )),
            ])
            .style(theme::base_style())
            .wrap(Wrap { trim: true }),
            inner,
        );
        return;
    }

    let lines: Vec<Line> = sig
        .guarded
        .verdict
        .reasons
        .iter()
        .take(8)
        .map(|reason| {
            let (text, severe) = format_breaker_reason(reason);
            let style = if severe {
                theme::negative_style()
            } else {
                theme::drift_alert_style()
            };
            Line::from(Span::styled(format!("• {text}"), style))
        })
        .collect();

    frame.render_widget(
        Paragraph::new(lines)
            .style(theme::base_style())
            .wrap(Wrap { trim: true }),
        inner,
    );
}

fn render_drift_table_panel(
    frame: &mut Frame,
    area: Rect,
    signal: Option<&DailySignalSnapshot>,
    scroll: usize,
) {
    let block = panel_block("Monitoreo de Drift por Feature (KS / PSI ordenado por PSI desc)");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let Some(sig) = signal else {
        frame.render_widget(
            Paragraph::new("Sin reporte de drift disponible.").style(theme::muted_style()),
            inner,
        );
        return;
    };

    let Some(report) = &sig.drift_report else {
        frame.render_widget(
            Paragraph::new("Drift deshabilitado. Ejecuta con --drift-window 60.")
                .style(theme::muted_style()),
            inner,
        );
        return;
    };

    let mut sorted: Vec<&FeatureDriftMetrics> = report.features.iter().collect();
    sorted.sort_by(|a, b| b.psi.total_cmp(&a.psi));

    let skip = scroll.min(sorted.len().saturating_sub(1));
    let cfg = &sig.breaker_config;

    let header = Row::new(["Feature", "PSI", "KS Stat", "KS p-val", "N", "Estado"])
        .style(theme::table_header_style());

    let rows: Vec<Row> = sorted
        .into_iter()
        .skip(skip)
        .take(24)
        .map(|m| {
            let (state_label, state_style) = if m.non_finite_count > 0
                || !m.psi.is_finite()
                || m.psi >= cfg.psi_trip_threshold
                || m.ks_stat >= cfg.ks_trip_threshold
            {
                ("SEVERE", theme::negative_style().add_modifier(Modifier::BOLD))
            } else if m.psi >= cfg.psi_warning_threshold || m.ks_stat >= cfg.ks_warning_threshold {
                ("WARNING", theme::drift_alert_style())
            } else {
                ("OK", theme::positive_style())
            };

            Row::new(vec![
                Cell::from(m.feature_name.clone()).style(theme::base_style()),
                Cell::from(format!("{:.4}", m.psi)).style(state_style),
                Cell::from(format!("{:.4}", m.ks_stat)).style(state_style),
                Cell::from(format!("{:.4}", m.ks_p_value)).style(theme::muted_style()),
                Cell::from(m.sample_size.to_string()).style(theme::muted_style()),
                Cell::from(state_label).style(state_style),
            ])
        })
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Percentage(34),
            Constraint::Percentage(14),
            Constraint::Percentage(14),
            Constraint::Percentage(14),
            Constraint::Percentage(10),
            Constraint::Percentage(14),
        ],
    )
    .header(header)
    .style(theme::base_style());

    frame.render_widget(table, inner);
}

fn render_equity_chart_panel(frame: &mut Frame, area: Rect, portfolio: Option<&PortfolioSnapshot>) {
    let title = match portfolio {
        Some(p) if p.in_sample_overlap => {
            "Curva de Capital (Estrategia vs Buy & Hold — IN-SAMPLE)"
        }
        _ => "Curva de Capital (Estrategia vs Buy & Hold)",
    };
    let block = panel_block(title);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let Some(p) = portfolio else {
        frame.render_widget(
            Paragraph::new(
                "Simulación no disponible. Conecta TimescaleDB o pasa --ohlcv-path <csv>.",
            )
            .style(theme::muted_style())
            .wrap(Wrap { trim: true }),
            inner,
        );
        return;
    };

    if p.strategy.equity_curve.is_empty() {
        frame.render_widget(
            Paragraph::new("Curva de capital vacía.").style(theme::muted_style()),
            inner,
        );
        return;
    }

    let strat_pts = downsample_equity(&p.strategy.equity_curve, MAX_CHART_POINTS);
    let bh_pts = downsample_equity(&p.buy_and_hold.equity_curve, MAX_CHART_POINTS);

    let max_x = p
        .strategy
        .equity_curve
        .len()
        .saturating_sub(1)
        .max(1) as f64;

    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(_, y) in strat_pts.iter().chain(bh_pts.iter()) {
        if y.is_finite() {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    if !min_y.is_finite() || !max_y.is_finite() {
        min_y = 0.0;
        max_y = 1.0;
    }
    if (max_y - min_y).abs() < 1e-6 {
        min_y = (min_y - 1.0).max(0.0);
        max_y += 1.0;
    }

    let start_label = p
        .strategy
        .start_date
        .map(|d| d.format("%Y-%m").to_string())
        .unwrap_or_else(|| "Inicio".to_string());
    let end_label = p
        .strategy
        .end_date
        .map(|d| d.format("%Y-%m").to_string())
        .unwrap_or_else(|| "Fin".to_string());

    let mid_y = (min_y + max_y) * 0.5;
    let datasets = vec![
        Dataset::default()
            .name("Buy & Hold NVDA")
            .marker(Marker::Braille)
            .graph_type(GraphType::Line)
            .style(theme::benchmark_style())
            .data(&bh_pts),
        Dataset::default()
            .name("Estrategia")
            .marker(Marker::Braille)
            .graph_type(GraphType::Line)
            .style(theme::strategy_style().add_modifier(Modifier::BOLD))
            .data(&strat_pts),
    ];

    let chart = Chart::new(datasets)
        .style(theme::base_style())
        .x_axis(
            Axis::default()
                .style(theme::muted_style())
                .bounds([0.0, max_x])
                .labels(vec![
                    Span::styled(start_label, theme::muted_style()),
                    Span::styled(end_label, theme::muted_style()),
                ]),
        )
        .y_axis(
            Axis::default()
                .style(theme::muted_style())
                .bounds([min_y, max_y])
                .labels(vec![
                    Span::styled(format_compact_usd(min_y), theme::muted_style()),
                    Span::styled(format_compact_usd(mid_y), theme::muted_style()),
                    Span::styled(format_compact_usd(max_y), theme::muted_style()),
                ]),
        );

    frame.render_widget(chart, inner);
}

fn render_metrics_comparison_panel(
    frame: &mut Frame,
    area: Rect,
    portfolio: Option<&PortfolioSnapshot>,
) {
    let block = panel_block("Métricas Paper Trading vs. Buy & Hold");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let Some(p) = portfolio else {
        frame.render_widget(
            Paragraph::new("Sin métricas de simulación.").style(theme::muted_style()),
            inner,
        );
        return;
    };

    let s: &PerformanceMetrics = &p.strategy.metrics;
    let b: &PerformanceMetrics = &p.buy_and_hold.metrics;

    let header = Row::new(["Métrica", "Estrategia", "Buy & Hold"]).style(theme::table_header_style());
    let rows = vec![
        Row::new(vec![
            Cell::from("Capital Final").style(theme::muted_style()),
            Cell::from(format_compact_usd(s.final_equity))
                .style(theme::strategy_style().add_modifier(Modifier::BOLD)),
            Cell::from(format_compact_usd(b.final_equity)).style(theme::benchmark_style()),
        ]),
        Row::new(vec![
            Cell::from("CAGR").style(theme::muted_style()),
            Cell::from(format!("{:+.2}%", s.cagr * 100.0)).style(theme::signed_value_style(s.cagr)),
            Cell::from(format!("{:+.2}%", b.cagr * 100.0)).style(theme::signed_value_style(b.cagr)),
        ]),
        Row::new(vec![
            Cell::from("Sharpe Ratio").style(theme::muted_style()),
            Cell::from(format!("{:.3}", s.sharpe_ratio))
                .style(theme::signed_value_style(s.sharpe_ratio)),
            Cell::from(format!("{:.3}", b.sharpe_ratio))
                .style(theme::signed_value_style(b.sharpe_ratio)),
        ]),
        Row::new(vec![
            Cell::from("Max Drawdown").style(theme::muted_style()),
            Cell::from(format!("-{:.2}%", s.max_drawdown * 100.0)).style(theme::negative_style()),
            Cell::from(format!("-{:.2}%", b.max_drawdown * 100.0)).style(theme::negative_style()),
        ]),
        Row::new(vec![
            Cell::from("Calmar Ratio").style(theme::muted_style()),
            Cell::from(format!("{:.3}", s.calmar_ratio)).style(theme::base_style()),
            Cell::from(format!("{:.3}", b.calmar_ratio)).style(theme::base_style()),
        ]),
        Row::new(vec![
            Cell::from("Volatilidad An.").style(theme::muted_style()),
            Cell::from(format!("{:.2}%", s.annualized_volatility * 100.0)).style(theme::base_style()),
            Cell::from(format!("{:.2}%", b.annualized_volatility * 100.0)).style(theme::base_style()),
        ]),
        Row::new(vec![
            Cell::from("Tiempo Mercado").style(theme::muted_style()),
            Cell::from(format!("{:.1}%", s.time_in_market * 100.0)).style(theme::base_style()),
            Cell::from(format!("{:.1}%", b.time_in_market * 100.0)).style(theme::base_style()),
        ]),
        Row::new(vec![
            Cell::from("Trades / Stops").style(theme::muted_style()),
            Cell::from(format!("{} / {}", s.total_trades, s.stop_loss_triggers))
                .style(theme::base_style()),
            Cell::from(format!("{} / 0", b.total_trades)).style(theme::muted_style()),
        ]),
        Row::new(vec![
            Cell::from("CB Warn / Trip").style(theme::muted_style()),
            Cell::from(format!(
                "{} / {}",
                s.circuit_breaker_warnings, s.circuit_breaker_trips
            ))
            .style(if s.circuit_breaker_trips > 0 {
                theme::negative_style()
            } else if s.circuit_breaker_warnings > 0 {
                theme::warning_style()
            } else {
                theme::positive_style()
            }),
            Cell::from("0 / 0").style(theme::muted_style()),
        ]),
    ];

    let table = Table::new(
        rows,
        [
            Constraint::Percentage(42),
            Constraint::Percentage(29),
            Constraint::Percentage(29),
        ],
    )
    .header(header)
    .style(theme::base_style());

    frame.render_widget(table, inner);
}

fn render_recent_trades_panel(
    frame: &mut Frame,
    area: Rect,
    portfolio: Option<&PortfolioSnapshot>,
    scroll: usize,
) {
    let block = panel_block("Últimas Operaciones (Paper Trading)");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let Some(p) = portfolio else {
        frame.render_widget(
            Paragraph::new("Sin historial de operaciones.").style(theme::muted_style()),
            inner,
        );
        return;
    };

    if p.strategy.trades.is_empty() {
        frame.render_widget(
            Paragraph::new("Sin operaciones ejecutadas en la ventana.").style(theme::muted_style()),
            inner,
        );
        return;
    }

    let header =
        Row::new(["Fecha", "Lado", "Precio", "Motivo", "PnL"]).style(theme::table_header_style());

    let skip = scroll.min(p.strategy.trades.len().saturating_sub(1));
    let rows: Vec<Row> = p
        .strategy
        .trades
        .iter()
        .rev()
        .skip(skip)
        .take(14)
        .map(|t| {
            let (side_str, side_style) = match t.side {
                TradeSide::Buy => ("BUY", theme::positive_style().add_modifier(Modifier::BOLD)),
                TradeSide::Sell => ("SELL", theme::negative_style().add_modifier(Modifier::BOLD)),
            };
            let reason_str = match t.reason {
                TradeReason::SignalRebalance => "Signal",
                TradeReason::SignalExit => "Exit",
                TradeReason::StopLoss => "StopLoss",
                TradeReason::CircuitBreakerTrip => "CB Trip",
                TradeReason::BuyAndHoldEntry => "B&H",
            };
            let (pnl_str, pnl_style) = match t.realized_pnl {
                Some(pnl) => (format!("{pnl:+.0}"), theme::signed_value_style(pnl)),
                None => ("—".to_string(), theme::muted_style()),
            };

            Row::new(vec![
                Cell::from(t.date.format("%Y-%m-%d").to_string()).style(theme::muted_style()),
                Cell::from(side_str).style(side_style),
                Cell::from(format!("${:.2}", t.execution_price)).style(theme::base_style()),
                Cell::from(reason_str).style(if t.reason == TradeReason::StopLoss {
                    theme::warning_style()
                } else {
                    theme::base_style()
                }),
                Cell::from(pnl_str).style(pnl_style),
            ])
        })
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Percentage(24),
            Constraint::Percentage(12),
            Constraint::Percentage(20),
            Constraint::Percentage(22),
            Constraint::Percentage(22),
        ],
    )
    .header(header)
    .style(theme::base_style());

    frame.render_widget(table, inner);
}

fn downsample_equity(curve: &[EquityPoint], max_points: usize) -> Vec<(f64, f64)> {
    if curve.is_empty() {
        return Vec::new();
    }
    if curve.len() <= max_points || max_points < 2 {
        return curve
            .iter()
            .enumerate()
            .map(|(i, pt)| (i as f64, pt.equity))
            .collect();
    }

    let step = (curve.len() - 1) as f64 / (max_points - 1) as f64;
    let mut out = Vec::with_capacity(max_points);
    for idx in 0..max_points {
        let src = ((idx as f64) * step).round() as usize;
        let clamped = src.min(curve.len() - 1);
        out.push((clamped as f64, curve[clamped].equity));
    }
    out
}

fn format_compact_usd(value: f64) -> String {
    let abs = value.abs();
    if abs >= 1_000_000_000.0 {
        format!("${:.2}B", value / 1_000_000_000.0)
    } else if abs >= 1_000_000.0 {
        format!("${:.2}M", value / 1_000_000.0)
    } else if abs >= 1_000.0 {
        format!("${:.1}K", value / 1_000.0)
    } else {
        format!("${value:.0}")
    }
}

fn format_breaker_reason(reason: &BreakerReason) -> (String, bool) {
    match reason {
        BreakerReason::NonFiniteInput {
            step_index,
            feature_name,
            value_kind,
        } => (
            format!("Input no finito ({value_kind:?}) en '{feature_name}' paso {step_index}"),
            true,
        ),
        BreakerReason::FeatureSchemaMismatch { detail, .. } => {
            (format!("Schema mismatch: {detail}"), true)
        }
        BreakerReason::WindowSizeMismatch { expected, actual } => (
            format!("Window size mismatch: esperado {expected}, recibido {actual}"),
            true,
        ),
        BreakerReason::InferenceRuntimeFailure { message } => {
            (format!("Error ONNX runtime: {message}"), true)
        }
        BreakerReason::NonFiniteOutput {
            output_name,
            value_kind,
        } => (
            format!("Output no finito ({value_kind:?}) en '{output_name}'"),
            true,
        ),
        BreakerReason::OutputOutOfRange {
            output_name, value, ..
        } => (
            format!("Output fuera de rango '{output_name}' = {value:.4}"),
            true,
        ),
        BreakerReason::PsiThresholdExceeded {
            feature_name,
            psi,
            threshold,
            severe,
        } => (
            format!("PSI '{feature_name}' = {psi:.3} >= {threshold:.2}"),
            *severe,
        ),
        BreakerReason::KsThresholdExceeded {
            feature_name,
            ks_stat,
            threshold,
            severe,
        } => (
            format!("KS '{feature_name}' = {ks_stat:.3} >= {threshold:.2}"),
            *severe,
        ),
        BreakerReason::DriftRatioExceeded {
            drifted_count,
            total_features,
            ratio,
            max_allowed_ratio,
            severe,
        } => (
            format!(
                "Ratio de drift {drifted_count}/{total_features} ({:.1}%) > {:.1}%",
                ratio * 100.0,
                max_allowed_ratio * 100.0
            ),
            *severe,
        ),
    }
}

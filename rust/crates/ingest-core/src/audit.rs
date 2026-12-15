use std::collections::{BTreeMap, BTreeSet};

use chrono::{Datelike, NaiveDate, Weekday};
use shared_types::{AuditAnomaly, FundamentalEvent, RawMacroObservation, RawMarketBar};

/// Threshold for single-day `adj_close` jump that flags a potential unadjusted split or bad tick.
const EXTREME_ADJ_CLOSE_JUMP_THRESHOLD: f64 = 0.50;

/// Maximum consecutive missing weekdays (Mon-Fri) before flagging a calendar gap.
/// Standard US holidays leave 1 weekday missing (occasionally 2 for extraordinary closures).
const MAX_ALLOWED_MISSING_WEEKDAYS: i64 = 3;

#[derive(Debug, Clone)]
pub struct Gate1Report {
    pub valid_bars: Vec<RawMarketBar>,
    pub anomalies: Vec<AuditAnomaly>,
    pub dropped_rows: i64,
    pub missing_rows_count: i64,
}

/// Runs Gate 1 (Compuerta 1) validations on a single ticker's daily OHLCV bars:
/// 1. Uniqueness by `(timestamp, ticker)`
/// 2. OHLCV finite/positive/envelope integrity
/// 3. Split-adjustment sanity check on `adj_close`
/// 4. NYSE weekday calendar gap detection
pub fn validate_ticker_bars(ticker: &str, mut bars: Vec<RawMarketBar>) -> Gate1Report {
    bars.sort_by_key(|b| b.timestamp);

    let mut anomalies = Vec::new();
    let mut dropped_rows = 0_i64;
    let mut missing_rows_count = 0_i64;

    // 1. Uniqueness deduplication
    let mut deduped: BTreeMap<chrono::DateTime<chrono::Utc>, RawMarketBar> = BTreeMap::new();
    for bar in bars {
        if deduped.insert(bar.timestamp, bar.clone()).is_some() {
            anomalies.push(AuditAnomaly {
                ticker: ticker.to_string(),
                timestamp: Some(bar.timestamp.to_rfc3339()),
                code: "DUPLICATE_TIMESTAMP".to_string(),
                severity: "warning".to_string(),
                details: "Duplicate daily bar detected in provider payload; kept latest entry."
                    .to_string(),
            });
        }
    }

    // 2. OHLCV integrity check
    let mut valid_bars = Vec::with_capacity(deduped.len());
    for (_, bar) in deduped {
        let prices_valid = bar.open.is_finite()
            && bar.high.is_finite()
            && bar.low.is_finite()
            && bar.close.is_finite()
            && bar.adj_close.is_finite()
            && bar.open > 0.0
            && bar.high > 0.0
            && bar.low > 0.0
            && bar.close > 0.0
            && bar.adj_close > 0.0
            && bar.high + 1e-6 >= bar.low
            && bar.volume >= 0;

        if !prices_valid {
            dropped_rows += 1;
            anomalies.push(AuditAnomaly {
                ticker: ticker.to_string(),
                timestamp: Some(bar.timestamp.to_rfc3339()),
                code: "INVALID_OHLCV".to_string(),
                severity: "error".to_string(),
                details: format!(
                    "Dropped corrupted bar (O={}, H={}, L={}, C={}, Adj={}, V={})",
                    bar.open, bar.high, bar.low, bar.close, bar.adj_close, bar.volume
                ),
            });
            continue;
        }

        if bar.volume == 0 {
            anomalies.push(AuditAnomaly {
                ticker: ticker.to_string(),
                timestamp: Some(bar.timestamp.to_rfc3339()),
                code: "ZERO_VOLUME".to_string(),
                severity: "warning".to_string(),
                details: "Bar has zero reported trading volume.".to_string(),
            });
        }

        valid_bars.push(bar);
    }

    // 3 & 4. Sequential checks: split-adjustment jump & weekday calendar gaps
    for pair in valid_bars.windows(2) {
        let prev = &pair[0];
        let curr = &pair[1];

        let adj_rel_change = (curr.adj_close - prev.adj_close).abs() / prev.adj_close;
        if adj_rel_change > EXTREME_ADJ_CLOSE_JUMP_THRESHOLD {
            anomalies.push(AuditAnomaly {
                ticker: ticker.to_string(),
                timestamp: Some(curr.timestamp.to_rfc3339()),
                code: "EXTREME_ADJ_CLOSE_JUMP".to_string(),
                severity: "warning".to_string(),
                details: format!(
                    "Single-day adj_close jump of {:.2}% ({:.4} -> {:.4}); verify split adjustment.",
                    adj_rel_change * 100.0,
                    prev.adj_close,
                    curr.adj_close
                ),
            });
        }

        let missing_weekdays =
            count_weekdays_strictly_between(prev.timestamp.date_naive(), curr.timestamp.date_naive());
        if missing_weekdays > MAX_ALLOWED_MISSING_WEEKDAYS {
            missing_rows_count += missing_weekdays;
            anomalies.push(AuditAnomaly {
                ticker: ticker.to_string(),
                timestamp: Some(curr.timestamp.to_rfc3339()),
                code: "CALENDAR_GAP".to_string(),
                severity: "warning".to_string(),
                details: format!(
                    "Gap of {} weekdays between {} and {}.",
                    missing_weekdays,
                    prev.timestamp.date_naive(),
                    curr.timestamp.date_naive()
                ),
            });
        }
    }

    Gate1Report {
        valid_bars,
        anomalies,
        dropped_rows,
        missing_rows_count,
    }
}

/// Compares a ticker's trading dates against the reference ticker (`NVDA`) within their
/// overlapping date range to detect missing NYSE sessions.
pub fn validate_cross_ticker_calendar(
    reference_ticker: &str,
    reference_dates: &BTreeSet<NaiveDate>,
    ticker: &str,
    ticker_bars: &[RawMarketBar],
) -> (i64, Vec<AuditAnomaly>) {
    if ticker == reference_ticker || reference_dates.is_empty() || ticker_bars.is_empty() {
        return (0, Vec::new());
    }

    let ticker_dates: BTreeSet<NaiveDate> = ticker_bars
        .iter()
        .map(|b| b.timestamp.date_naive())
        .collect();

    let overlap_start = (*reference_dates.first().unwrap()).max(*ticker_dates.first().unwrap());
    let overlap_end = (*reference_dates.last().unwrap()).min(*ticker_dates.last().unwrap());

    if overlap_start > overlap_end {
        return (0, Vec::new());
    }

    let missing_dates: Vec<NaiveDate> = reference_dates
        .range(overlap_start..=overlap_end)
        .filter(|d| !ticker_dates.contains(*d))
        .copied()
        .collect();

    if missing_dates.is_empty() {
        return (0, Vec::new());
    }

    let sample: Vec<String> = missing_dates
        .iter()
        .take(5)
        .map(|d| d.to_string())
        .collect();

    let anomaly = AuditAnomaly {
        ticker: ticker.to_string(),
        timestamp: missing_dates.first().map(|d| d.to_string()),
        code: "MISSING_REFERENCE_TRADING_DAYS".to_string(),
        severity: "warning".to_string(),
        details: format!(
            "Missing {} trading day(s) relative to {} in [{}..={}]. Sample: [{}]",
            missing_dates.len(),
            reference_ticker,
            overlap_start,
            overlap_end,
            sample.join(", ")
        ),
    };

    (missing_dates.len() as i64, vec![anomaly])
}

fn count_weekdays_strictly_between(start: NaiveDate, end: NaiveDate) -> i64 {
    if end <= start {
        return 0;
    }
    let mut count = 0_i64;
    let mut cursor = start.succ_opt();
    while let Some(day) = cursor {
        if day >= end {
            break;
        }
        if !matches!(day.weekday(), Weekday::Sat | Weekday::Sun) {
            count += 1;
        }
        cursor = day.succ_opt();
    }
    count
}

#[derive(Debug, Clone)]
pub struct MacroGate1Report {
    pub valid_observations: Vec<RawMacroObservation>,
    pub anomalies: Vec<AuditAnomaly>,
    pub dropped_rows: i64,
}

/// Runs Gate 1 Point-in-Time validations on a macro series:
/// 1. Deduplication by `(observation_date, release_date)`
/// 2. Finite numeric values (and strictly positive for VIX)
/// 3. Strict Point-in-Time invariant: `release_date >= observation_date` for all series,
///    and `release_date > observation_date` for monthly lagged series (`CPIAUCSL`, `FEDFUNDS`).
pub fn validate_macro_series(
    series_id: &str,
    observations: Vec<RawMacroObservation>,
) -> MacroGate1Report {
    let mut anomalies = Vec::new();
    let mut dropped_rows = 0_i64;

    if observations.is_empty() {
        anomalies.push(AuditAnomaly {
            ticker: series_id.to_string(),
            timestamp: None,
            code: "EMPTY_MACRO_SERIES".to_string(),
            severity: "error".to_string(),
            details: "Provider returned zero macro observations.".to_string(),
        });
        return MacroGate1Report {
            valid_observations: Vec::new(),
            anomalies,
            dropped_rows,
        };
    }

    let requires_strict_lag = matches!(series_id, "CPIAUCSL" | "FEDFUNDS");
    let mut deduped: BTreeMap<(NaiveDate, NaiveDate), RawMacroObservation> = BTreeMap::new();

    for obs in observations {
        if !obs.value.is_finite() || (series_id == "VIX" && obs.value <= 0.0) {
            dropped_rows += 1;
            anomalies.push(AuditAnomaly {
                ticker: series_id.to_string(),
                timestamp: Some(obs.observation_date.to_string()),
                code: "INVALID_MACRO_VALUE".to_string(),
                severity: "error".to_string(),
                details: format!("Dropped non-finite or invalid value: {}", obs.value),
            });
            continue;
        }

        if obs.release_date < obs.observation_date {
            dropped_rows += 1;
            anomalies.push(AuditAnomaly {
                ticker: series_id.to_string(),
                timestamp: Some(obs.observation_date.to_string()),
                code: "PIT_RELEASE_BEFORE_OBSERVATION".to_string(),
                severity: "error".to_string(),
                details: format!(
                    "Dropped look-ahead row: release_date ({}) < observation_date ({}).",
                    obs.release_date, obs.observation_date
                ),
            });
            continue;
        }

        if requires_strict_lag && obs.release_date == obs.observation_date {
            dropped_rows += 1;
            anomalies.push(AuditAnomaly {
                ticker: series_id.to_string(),
                timestamp: Some(obs.observation_date.to_string()),
                code: "MONTHLY_PIT_ZERO_LAG".to_string(),
                severity: "error".to_string(),
                details: format!(
                    "Dropped monthly macro row with release_date == observation_date ({}) to prevent look-ahead bias.",
                    obs.observation_date
                ),
            });
            continue;
        }

        let key = (obs.observation_date, obs.release_date);
        if deduped.insert(key, obs).is_some() {
            anomalies.push(AuditAnomaly {
                ticker: series_id.to_string(),
                timestamp: Some(key.0.to_string()),
                code: "DUPLICATE_MACRO_VINTAGE".to_string(),
                severity: "warning".to_string(),
                details: format!(
                    "Duplicate macro vintage for observation_date={}, release_date={}; kept latest.",
                    key.0, key.1
                ),
            });
        }
    }

    MacroGate1Report {
        valid_observations: deduped.into_values().collect(),
        anomalies,
        dropped_rows,
    }
}

#[derive(Debug, Clone)]
pub struct FundamentalGate1Report {
    pub valid_events: Vec<FundamentalEvent>,
    pub anomalies: Vec<AuditAnomaly>,
    pub dropped_rows: i64,
}

/// Runs Gate 1 Point-in-Time validations on SEC EDGAR fundamental events:
/// 1. Deduplication by `(event_type, filing_date, fiscal_period)`
/// 2. Strict Point-in-Time invariant: `filing_date >= period_end_date` when `period_end_date` exists
/// 3. Finite numeric checks on `revenue`, `eps_actual`, `yoy_rev_growth`
pub fn validate_fundamental_events(
    ticker: &str,
    events: Vec<FundamentalEvent>,
) -> FundamentalGate1Report {
    let mut anomalies = Vec::new();
    let mut dropped_rows = 0_i64;

    if events.is_empty() {
        anomalies.push(AuditAnomaly {
            ticker: ticker.to_string(),
            timestamp: None,
            code: "EMPTY_FUNDAMENTAL_EVENTS".to_string(),
            severity: "error".to_string(),
            details: "SEC EDGAR returned zero fundamental events.".to_string(),
        });
        return FundamentalGate1Report {
            valid_events: Vec::new(),
            anomalies,
            dropped_rows,
        };
    }

    let mut deduped: BTreeMap<(NaiveDate, String, String), FundamentalEvent> = BTreeMap::new();

    for ev in events {
        if let Some(period_end) = ev.period_end_date {
            if ev.filing_date < period_end {
                dropped_rows += 1;
                anomalies.push(AuditAnomaly {
                    ticker: ticker.to_string(),
                    timestamp: Some(ev.filing_date.to_string()),
                    code: "PIT_FILING_BEFORE_PERIOD_END".to_string(),
                    severity: "error".to_string(),
                    details: format!(
                        "Dropped {} {}: filing_date ({}) < period_end_date ({}).",
                        ev.event_type, ev.fiscal_period, ev.filing_date, period_end
                    ),
                });
                continue;
            }
        }

        let numeric_valid = ev
            .revenue
            .map(|v| v.is_finite() && v > 0.0)
            .unwrap_or(true)
            && ev.eps_actual.map(|v| v.is_finite()).unwrap_or(true)
            && ev.yoy_rev_growth.map(|v| v.is_finite()).unwrap_or(true);

        if !numeric_valid {
            dropped_rows += 1;
            anomalies.push(AuditAnomaly {
                ticker: ticker.to_string(),
                timestamp: Some(ev.filing_date.to_string()),
                code: "INVALID_FUNDAMENTAL_METRICS".to_string(),
                severity: "error".to_string(),
                details: format!(
                    "Dropped {} {} due to invalid numeric fields (rev={:?}, eps={:?}, yoy={:?}).",
                    ev.event_type, ev.fiscal_period, ev.revenue, ev.eps_actual, ev.yoy_rev_growth
                ),
            });
            continue;
        }

        if ev.revenue.is_none() || ev.eps_actual.is_none() {
            anomalies.push(AuditAnomaly {
                ticker: ticker.to_string(),
                timestamp: Some(ev.filing_date.to_string()),
                code: "MISSING_XBRL_METRIC".to_string(),
                severity: "warning".to_string(),
                details: format!(
                    "{} {} (filed {}) missing revenue={:?} or eps_actual={:?}.",
                    ev.event_type,
                    ev.fiscal_period,
                    ev.filing_date,
                    ev.revenue.is_none(),
                    ev.eps_actual.is_none()
                ),
            });
        }

        let key = (
            ev.filing_date,
            ev.event_type.clone(),
            ev.fiscal_period.clone(),
        );
        if deduped.insert(key.clone(), ev).is_some() {
            anomalies.push(AuditAnomaly {
                ticker: ticker.to_string(),
                timestamp: Some(key.0.to_string()),
                code: "DUPLICATE_FUNDAMENTAL_EVENT".to_string(),
                severity: "warning".to_string(),
                details: format!(
                    "Duplicate {} {} filed on {}; kept latest.",
                    key.1, key.2, key.0
                ),
            });
        }
    }

    FundamentalGate1Report {
        valid_events: deduped.into_values().collect(),
        anomalies,
        dropped_rows,
    }
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;
    use chrono::Utc;

    use super::*;

    fn make_bar(date: (i32, u32, u32), close: f64, adj_close: f64, volume: i64) -> RawMarketBar {
        RawMarketBar {
            timestamp: Utc.with_ymd_and_hms(date.0, date.1, date.2, 0, 0, 0).unwrap(),
            ticker: "NVDA".to_string(),
            open: close,
            high: close * 1.01,
            low: close * 0.99,
            close,
            volume,
            adj_close,
            source: "yahoo_finance".to_string(),
        }
    }

    #[test]
    fn detects_duplicates_and_corrupted_ohlcv() {
        let mut bad = make_bar((2024, 6, 4), -10.0, -10.0, 100);
        bad.low = -12.0;
        let bars = vec![
            make_bar((2024, 6, 3), 100.0, 100.0, 1000),
            make_bar((2024, 6, 3), 101.0, 101.0, 1100),
            bad,
            make_bar((2024, 6, 5), 102.0, 102.0, 1200),
        ];

        let report = validate_ticker_bars("NVDA", bars);
        assert_eq!(report.valid_bars.len(), 2);
        assert_eq!(report.dropped_rows, 1);
        assert!(report
            .anomalies
            .iter()
            .any(|a| a.code == "DUPLICATE_TIMESTAMP"));
        assert!(report.anomalies.iter().any(|a| a.code == "INVALID_OHLCV"));
    }

    #[test]
    fn flags_unadjusted_split_jump_on_adj_close() {
        // Properly adjusted split: raw close drops 10x, adj_close stays smooth -> no jump warning
        let adjusted = vec![
            make_bar((2024, 6, 7), 1200.0, 120.0, 1000),
            make_bar((2024, 6, 10), 121.0, 121.0, 1000),
        ];
        let ok_report = validate_ticker_bars("NVDA", adjusted);
        assert!(ok_report.anomalies.is_empty());

        // Unadjusted split: adj_close drops 90% -> warning
        let unadjusted = vec![
            make_bar((2024, 6, 7), 1200.0, 1200.0, 1000),
            make_bar((2024, 6, 10), 121.0, 121.0, 1000),
        ];
        let bad_report = validate_ticker_bars("NVDA", unadjusted);
        assert!(bad_report
            .anomalies
            .iter()
            .any(|a| a.code == "EXTREME_ADJ_CLOSE_JUMP"));
    }

    #[test]
    fn detects_cross_ticker_missing_sessions() {
        let ref_dates: BTreeSet<NaiveDate> = [
            NaiveDate::from_ymd_opt(2024, 6, 3).unwrap(),
            NaiveDate::from_ymd_opt(2024, 6, 4).unwrap(),
            NaiveDate::from_ymd_opt(2024, 6, 5).unwrap(),
        ]
        .into_iter()
        .collect();

        let peer_bars = vec![
            make_bar((2024, 6, 3), 50.0, 50.0, 100),
            make_bar((2024, 6, 5), 51.0, 51.0, 100),
        ];

        let (missing, anomalies) =
            validate_cross_ticker_calendar("NVDA", &ref_dates, "AMD", &peer_bars);
        assert_eq!(missing, 1);
        assert_eq!(anomalies.len(), 1);
        assert_eq!(anomalies[0].code, "MISSING_REFERENCE_TRADING_DAYS");
    }

    #[test]
    fn rejects_monthly_macro_zero_lag_lookahead() {
        let obs = vec![
            RawMacroObservation {
                observation_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                series_id: "CPIAUCSL".to_string(),
                value: 309.685,
                release_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(), // invalid look-ahead
                source: "fred_alfred".to_string(),
            },
            RawMacroObservation {
                observation_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                series_id: "CPIAUCSL".to_string(),
                value: 309.685,
                release_date: NaiveDate::from_ymd_opt(2024, 2, 13).unwrap(), // valid PIT
                source: "fred_alfred".to_string(),
            },
        ];

        let report = validate_macro_series("CPIAUCSL", obs);
        assert_eq!(report.valid_observations.len(), 1);
        assert_eq!(report.dropped_rows, 1);
        assert!(report
            .anomalies
            .iter()
            .any(|a| a.code == "MONTHLY_PIT_ZERO_LAG"));
    }

    #[test]
    fn rejects_fundamental_filing_before_period_end() {
        let events = vec![
            FundamentalEvent {
                ticker: "NVDA".to_string(),
                event_type: "10-Q".to_string(),
                fiscal_period: "FY2025Q2".to_string(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2024, 7, 28).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2024, 7, 1).unwrap(), // invalid
                eps_actual: Some(0.67),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(30_040_000_000.0),
                yoy_rev_growth: Some(1.22),
                source: "sec_edgar".to_string(),
                raw_payload: serde_json::json!({}),
            },
            FundamentalEvent {
                ticker: "NVDA".to_string(),
                event_type: "10-Q".to_string(),
                fiscal_period: "FY2025Q2".to_string(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2024, 7, 28).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2024, 8, 28).unwrap(), // valid
                eps_actual: Some(0.67),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(30_040_000_000.0),
                yoy_rev_growth: Some(1.22),
                source: "sec_edgar".to_string(),
                raw_payload: serde_json::json!({}),
            },
        ];

        let report = validate_fundamental_events("NVDA", events);
        assert_eq!(report.valid_events.len(), 1);
        assert_eq!(report.dropped_rows, 1);
        assert!(report
            .anomalies
            .iter()
            .any(|a| a.code == "PIT_FILING_BEFORE_PERIOD_END"));
    }
}

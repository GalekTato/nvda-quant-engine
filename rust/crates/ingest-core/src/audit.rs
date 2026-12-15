use std::collections::{BTreeMap, BTreeSet};

use chrono::{Datelike, NaiveDate, Weekday};
use shared_types::{AuditAnomaly, RawMarketBar};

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
}

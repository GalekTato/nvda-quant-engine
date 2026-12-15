use serde::{Deserialize, Serialize};
use shared_types::{AuditAnomaly, EngineeredFeatureRow};

use crate::features::{
    all_features_finite, all_targets_finite, compute_feature_set_v1, FeatureComputationOutput,
    FeatureInputs, TARGET_HORIZON_SESSIONS, WARMUP_SESSIONS,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate2Report {
    pub passed: bool,
    pub total_rows: usize,
    pub warmup_rows: usize,
    pub valid_rows: usize,
    pub valid_rows_with_targets: usize,
    pub tail_rows_null_targets: usize,
    pub invalid_post_warmup_rows: usize,
    pub feature_null_or_non_finite_count: usize,
    pub target_unexpected_null_or_non_finite_count: usize,
    pub tail_unexpected_non_null_targets: usize,
    pub pit_macro_violations: usize,
    pub pit_fundamental_violations: usize,
    pub pit_counterfactual_checks: usize,
    pub pit_counterfactual_mismatches: usize,
    pub range_violations: usize,
    pub ticker_alignment_fallbacks: usize,
    pub eps_surprise_from_consensus: usize,
    pub eps_surprise_from_prior_year_proxy: usize,
    pub eps_surprise_zero_fallback: usize,
    pub anomalies: Vec<AuditAnomaly>,
}

/// Executes full Compuerta 2 (Gate 2) audit on computed `v1.0` features:
/// 1. First 50 trading sessions strictly marked `is_valid_row = false`.
/// 2. Zero NULL / NaN / Inf across all 38 features on every valid row (`i >= 50`).
/// 3. Zero NULL / NaN / Inf across all 3 targets on valid rows except the last 5 trading sessions,
///    which MUST have `target_*_5d = NULL` without raising an error.
/// 4. Strict Point-in-Time audit (`release_date <= t`, `filing_date <= t`) + counterfactual
///    prefix-truncation verification proving bit-for-bit zero look-ahead bias on all 38 features.
/// 5. Domain sanity bounds (RSI in [0, 100], correlations in [-1, 1], volatilities >= 0, days >= 0).
pub fn audit_gate2(inputs: &FeatureInputs, output: &FeatureComputationOutput) -> Gate2Report {
    let rows = &output.rows;
    let n = rows.len();

    let mut report = Gate2Report {
        passed: false,
        total_rows: n,
        warmup_rows: 0,
        valid_rows: 0,
        valid_rows_with_targets: 0,
        tail_rows_null_targets: 0,
        invalid_post_warmup_rows: 0,
        feature_null_or_non_finite_count: 0,
        target_unexpected_null_or_non_finite_count: 0,
        tail_unexpected_non_null_targets: 0,
        pit_macro_violations: output.stats.pit_macro_violations,
        pit_fundamental_violations: output.stats.pit_fundamental_violations,
        pit_counterfactual_checks: 0,
        pit_counterfactual_mismatches: 0,
        range_violations: 0,
        ticker_alignment_fallbacks: output.stats.ticker_alignment_fallbacks,
        eps_surprise_from_consensus: output.stats.eps_surprise_from_consensus,
        eps_surprise_from_prior_year_proxy: output.stats.eps_surprise_from_prior_year_proxy,
        eps_surprise_zero_fallback: output.stats.eps_surprise_zero_fallback,
        anomalies: Vec::new(),
    };

    if report.pit_macro_violations > 0 {
        report.anomalies.push(AuditAnomaly {
            ticker: "MACRO".into(),
            timestamp: None,
            code: "PIT_MACRO_LEAKAGE".into(),
            severity: "error".into(),
            details: format!(
                "detected {} macro observations with release_date > t",
                report.pit_macro_violations
            ),
        });
    }
    if report.pit_fundamental_violations > 0 {
        report.anomalies.push(AuditAnomaly {
            ticker: "NVDA".into(),
            timestamp: None,
            code: "PIT_FUNDAMENTAL_LEAKAGE".into(),
            severity: "error".into(),
            details: format!(
                "detected {} fundamental events with filing_date > t",
                report.pit_fundamental_violations
            ),
        });
    }

    for (i, row) in rows.iter().enumerate() {
        let ts_str = row.timestamp.format("%Y-%m-%d").to_string();
        let is_tail = i + TARGET_HORIZON_SESSIONS >= n;

        if i < WARMUP_SESSIONS {
            if row.is_valid_row {
                report.anomalies.push(AuditAnomaly {
                    ticker: "NVDA".into(),
                    timestamp: Some(ts_str),
                    code: "WARMUP_MARKED_VALID".into(),
                    severity: "error".into(),
                    details: format!("row index {i} (< {WARMUP_SESSIONS}) has is_valid_row = true"),
                });
            } else {
                report.warmup_rows += 1;
            }
            continue;
        }

        if !row.is_valid_row {
            report.invalid_post_warmup_rows += 1;
            if report.anomalies.len() < 50 {
                report.anomalies.push(AuditAnomaly {
                    ticker: "NVDA".into(),
                    timestamp: Some(ts_str.clone()),
                    code: "POST_WARMUP_INVALID_ROW".into(),
                    severity: "error".into(),
                    details: format!("row index {i} (>= {WARMUP_SESSIONS}) has is_valid_row = false"),
                });
            }
            continue;
        }

        report.valid_rows += 1;

        if !all_features_finite(row) {
            report.feature_null_or_non_finite_count += 1;
            if report.anomalies.len() < 50 {
                report.anomalies.push(AuditAnomaly {
                    ticker: "NVDA".into(),
                    timestamp: Some(ts_str.clone()),
                    code: "INVALID_FEATURE_VALUE".into(),
                    severity: "error".into(),
                    details: format!("valid row index {i} contains NULL/NaN/Inf in features"),
                });
            }
        }

        if is_tail {
            if row.target_dir_5d.is_none()
                && row.target_ret_5d.is_none()
                && row.target_vol_5d.is_none()
            {
                report.tail_rows_null_targets += 1;
            } else {
                report.tail_unexpected_non_null_targets += 1;
                report.anomalies.push(AuditAnomaly {
                    ticker: "NVDA".into(),
                    timestamp: Some(ts_str.clone()),
                    code: "TAIL_NON_NULL_TARGET".into(),
                    severity: "error".into(),
                    details: format!(
                        "tail row index {i} (within last {TARGET_HORIZON_SESSIONS} sessions) has non-null target"
                    ),
                });
            }
        } else if all_targets_finite(row) {
            report.valid_rows_with_targets += 1;
        } else {
            report.target_unexpected_null_or_non_finite_count += 1;
            if report.anomalies.len() < 50 {
                report.anomalies.push(AuditAnomaly {
                    ticker: "NVDA".into(),
                    timestamp: Some(ts_str.clone()),
                    code: "INVALID_TARGET_VALUE".into(),
                    severity: "error".into(),
                    details: format!("non-tail valid row index {i} has NULL/NaN/Inf target"),
                });
            }
        }

        // Domain range sanity checks
        if let Some(reason) = check_row_bounds(row) {
            report.range_violations += 1;
            if report.anomalies.len() < 50 {
                report.anomalies.push(AuditAnomaly {
                    ticker: "NVDA".into(),
                    timestamp: Some(ts_str),
                    code: "FEATURE_OUT_OF_RANGE".into(),
                    severity: "error".into(),
                    details: reason,
                });
            }
        }
    }

    // Counterfactual Point-in-Time truncation verification on up to 5 post-warmup checkpoints
    if n > WARMUP_SESSIONS + 5 {
        let checkpoints = select_checkpoints(WARMUP_SESSIONS, n - 1, 5);
        for idx in checkpoints {
            report.pit_counterfactual_checks += 1;
            let cutoff = rows[idx].timestamp.date_naive();
            let truncated_inputs = truncate_inputs_as_of(inputs, cutoff);
            match compute_feature_set_v1(&truncated_inputs) {
                Ok(trunc_out) => {
                    if let Some(trunc_row) = trunc_out.rows.get(idx) {
                        if !features_equal_exact(&rows[idx], trunc_row) {
                            report.pit_counterfactual_mismatches += 1;
                            report.anomalies.push(AuditAnomaly {
                                ticker: "NVDA".into(),
                                timestamp: Some(cutoff.to_string()),
                                code: "PIT_COUNTERFACTUAL_MISMATCH".into(),
                                severity: "error".into(),
                                details: format!(
                                    "feature values at {cutoff} (idx {idx}) changed when truncating future data"
                                ),
                            });
                        }
                    } else {
                        report.pit_counterfactual_mismatches += 1;
                    }
                }
                Err(e) => {
                    report.pit_counterfactual_mismatches += 1;
                    report.anomalies.push(AuditAnomaly {
                        ticker: "NVDA".into(),
                        timestamp: Some(cutoff.to_string()),
                        code: "PIT_COUNTERFACTUAL_ERROR".into(),
                        severity: "error".into(),
                        details: format!("truncated recomputation failed at {cutoff}: {e}"),
                    });
                }
            }
        }
    }

    let expected_warmup = WARMUP_SESSIONS.min(n);
    report.passed = n > WARMUP_SESSIONS
        && report.warmup_rows == expected_warmup
        && report.invalid_post_warmup_rows == 0
        && report.feature_null_or_non_finite_count == 0
        && report.target_unexpected_null_or_non_finite_count == 0
        && report.tail_unexpected_non_null_targets == 0
        && report.pit_macro_violations == 0
        && report.pit_fundamental_violations == 0
        && report.pit_counterfactual_mismatches == 0
        && report.range_violations == 0
        && report.anomalies.is_empty();

    report
}

fn check_row_bounds(r: &EngineeredFeatureRow) -> Option<String> {
    if let Some(rsi) = r.nvda_rsi_14 {
        if !(0.0..=100.0).contains(&rsi) {
            return Some(format!("nvda_rsi_14 out of [0, 100]: {rsi}"));
        }
    }
    for (name, val) in [
        ("corr_nvda_soxx_20d", r.corr_nvda_soxx_20d),
        ("corr_nvda_qqq_20d", r.corr_nvda_qqq_20d),
        ("dow_sin", r.dow_sin),
        ("dow_cos", r.dow_cos),
        ("month_sin", r.month_sin),
        ("month_cos", r.month_cos),
    ] {
        if let Some(v) = val {
            if !(-1.000_001..=1.000_001).contains(&v) {
                return Some(format!("{name} out of [-1, 1]: {v}"));
            }
        }
    }
    for (name, val) in [
        ("nvda_realized_vol_5d", r.nvda_realized_vol_5d),
        ("nvda_realized_vol_20d", r.nvda_realized_vol_20d),
        ("nvda_atr_norm_14d", r.nvda_atr_norm_14d),
        ("nvda_garman_klass_vol", r.nvda_garman_klass_vol),
        ("nvda_rel_vol_20d", r.nvda_rel_vol_20d),
        ("vix_level", r.vix_level),
    ] {
        if let Some(v) = val {
            if v < 0.0 {
                return Some(format!("{name} must be >= 0, got {v}"));
            }
        }
    }
    if let Some(d) = r.days_to_next_earnings {
        if d < 0 {
            return Some(format!("days_to_next_earnings must be >= 0, got {d}"));
        }
    }
    if let Some(d) = r.days_since_last_earnings {
        if d < 0 {
            return Some(format!("days_since_last_earnings must be >= 0, got {d}"));
        }
    }
    None
}

fn select_checkpoints(start: usize, end: usize, count: usize) -> Vec<usize> {
    if count == 0 || start > end {
        return Vec::new();
    }
    if count == 1 || start == end {
        return vec![start];
    }
    let span = end - start;
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let idx = start + (span * k) / (count - 1);
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

fn truncate_inputs_as_of(inputs: &FeatureInputs, cutoff: chrono::NaiveDate) -> FeatureInputs {
    let mut market_bars = inputs.market_bars.clone();
    for bars in market_bars.values_mut() {
        bars.retain(|b| b.timestamp.date_naive() <= cutoff);
    }
    let macro_observations = inputs
        .macro_observations
        .iter()
        .filter(|o| o.release_date <= cutoff)
        .cloned()
        .collect();
    let fundamental_events = inputs
        .fundamental_events
        .iter()
        .filter(|e| e.filing_date <= cutoff)
        .cloned()
        .collect();

    FeatureInputs {
        market_bars,
        macro_observations,
        fundamental_events,
    }
}

fn features_equal_exact(a: &EngineeredFeatureRow, b: &EngineeredFeatureRow) -> bool {
    a.timestamp == b.timestamp
        && a.nvda_log_ret_1d == b.nvda_log_ret_1d
        && a.nvda_log_ret_5d == b.nvda_log_ret_5d
        && a.nvda_log_ret_20d == b.nvda_log_ret_20d
        && a.nvda_dist_sma20 == b.nvda_dist_sma20
        && a.nvda_dist_sma50 == b.nvda_dist_sma50
        && a.nvda_realized_vol_5d == b.nvda_realized_vol_5d
        && a.nvda_realized_vol_20d == b.nvda_realized_vol_20d
        && a.nvda_atr_norm_14d == b.nvda_atr_norm_14d
        && a.nvda_garman_klass_vol == b.nvda_garman_klass_vol
        && a.nvda_rsi_14 == b.nvda_rsi_14
        && a.nvda_macd_line == b.nvda_macd_line
        && a.nvda_macd_hist == b.nvda_macd_hist
        && a.nvda_bb_pos_20 == b.nvda_bb_pos_20
        && a.nvda_rel_vol_20d == b.nvda_rel_vol_20d
        && a.tsm_ret_5d == b.tsm_ret_5d
        && a.asml_ret_5d == b.asml_ret_5d
        && a.amd_ret_5d == b.amd_ret_5d
        && a.intc_ret_5d == b.intc_ret_5d
        && a.msft_ret_5d == b.msft_ret_5d
        && a.meta_ret_5d == b.meta_ret_5d
        && a.soxx_ret_5d == b.soxx_ret_5d
        && a.qqq_ret_5d == b.qqq_ret_5d
        && a.corr_nvda_soxx_20d == b.corr_nvda_soxx_20d
        && a.corr_nvda_qqq_20d == b.corr_nvda_qqq_20d
        && a.vix_level == b.vix_level
        && a.vix_chg_5d == b.vix_chg_5d
        && a.us10y_level == b.us10y_level
        && a.us10y_chg_5d == b.us10y_chg_5d
        && a.fed_funds_rate == b.fed_funds_rate
        && a.cpi_yoy == b.cpi_yoy
        && a.days_to_next_earnings == b.days_to_next_earnings
        && a.days_since_last_earnings == b.days_since_last_earnings
        && a.last_eps_surprise_pct == b.last_eps_surprise_pct
        && a.last_yoy_rev_growth == b.last_yoy_rev_growth
        && a.dow_sin == b.dow_sin
        && a.dow_cos == b.dow_cos
        && a.month_sin == b.month_sin
        && a.month_cos == b.month_cos
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Datelike, Duration, NaiveDate, TimeZone, Utc, Weekday};
    use serde_json::json;
    use shared_types::{FundamentalEvent, RawMacroObservation, RawMarketBar};
    use std::collections::HashMap;

    fn sample_inputs() -> FeatureInputs {
        let mut dates = Vec::new();
        let mut d = NaiveDate::from_ymd_opt(2021, 1, 4).unwrap();
        while dates.len() < 120 {
            if !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) {
                dates.push(d);
            }
            d += Duration::days(1);
        }

        let mut market_bars = HashMap::new();
        for (idx, ticker) in ["NVDA", "TSM", "ASML", "AMD", "INTC", "MSFT", "META", "SOXX", "QQQ"]
            .iter()
            .enumerate()
        {
            let bars = dates
                .iter()
                .enumerate()
                .map(|(i, &dt)| {
                    let px = 50.0 + (i as f64) * 0.3 + ((i + idx) % 5) as f64 * 0.4;
                    RawMarketBar {
                        timestamp: Utc.from_utc_datetime(&dt.and_hms_opt(21, 0, 0).unwrap()),
                        ticker: (*ticker).into(),
                        open: px * 0.99,
                        high: px * 1.02,
                        low: px * 0.98,
                        close: px,
                        volume: 2_000_000 + (i as i64) * 5_000,
                        adj_close: px,
                        source: "test".into(),
                    }
                })
                .collect();
            market_bars.insert((*ticker).to_string(), bars);
        }

        let mut macro_observations = Vec::new();
        for y in [2019, 2020, 2021] {
            for m in 1..=12 {
                let obs = NaiveDate::from_ymd_opt(y, m, 1).unwrap();
                macro_observations.push(RawMacroObservation {
                    observation_date: obs,
                    series_id: "CPIAUCSL".into(),
                    value: 250.0 + ((y - 2019) * 5) as f64 + m as f64 * 0.2,
                    release_date: obs + Duration::days(35),
                    source: "fred_alfred".into(),
                });
            }
        }
        macro_observations.push(RawMacroObservation {
            observation_date: NaiveDate::from_ymd_opt(2020, 11, 1).unwrap(),
            series_id: "FEDFUNDS".into(),
            value: 0.09,
            release_date: NaiveDate::from_ymd_opt(2020, 12, 1).unwrap(),
            source: "fred_alfred".into(),
        });
        for (i, &dt) in dates.iter().enumerate() {
            macro_observations.push(RawMacroObservation {
                observation_date: dt,
                series_id: "VIX".into(),
                value: 18.0 + (i % 7) as f64 * 0.5,
                release_date: dt,
                source: "yahoo_vix".into(),
            });
            macro_observations.push(RawMacroObservation {
                observation_date: dt,
                series_id: "DGS10".into(),
                value: 1.2 + (i % 9) as f64 * 0.03,
                release_date: dt,
                source: "fred_alfred".into(),
            });
        }

        let fundamental_events = vec![
            FundamentalEvent {
                ticker: "NVDA".into(),
                event_type: "10-Q".into(),
                fiscal_period: "FY2021Q3".into(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2020, 10, 25).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2020, 11, 18).unwrap(),
                eps_actual: Some(2.12),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(4_726_000_000.0),
                yoy_rev_growth: Some(0.568),
                source: "sec_edgar".into(),
                raw_payload: json!({ "prior_year_eps": 1.45 }),
            },
            FundamentalEvent {
                ticker: "NVDA".into(),
                event_type: "10-K".into(),
                fiscal_period: "FY2021FY".into(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2021, 1, 31).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2021, 2, 26).unwrap(),
                eps_actual: Some(6.90),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(16_675_000_000.0),
                yoy_rev_growth: Some(0.527),
                source: "sec_edgar".into(),
                raw_payload: json!({ "prior_year_eps": 4.52 }),
            },
        ];

        FeatureInputs {
            market_bars,
            macro_observations,
            fundamental_events,
        }
    }

    #[test]
    fn gate2_audit_passes_on_clean_dataset() {
        let inputs = sample_inputs();
        let output = compute_feature_set_v1(&inputs).unwrap();
        let report = audit_gate2(&inputs, &output);

        assert!(report.passed, "Gate 2 failed unexpectedly: {:?}", report.anomalies);
        assert_eq!(report.total_rows, 120);
        assert_eq!(report.warmup_rows, 50);
        assert_eq!(report.valid_rows, 70);
        assert_eq!(report.valid_rows_with_targets, 65);
        assert_eq!(report.tail_rows_null_targets, 5);
        assert_eq!(report.pit_counterfactual_checks, 5);
        assert_eq!(report.pit_counterfactual_mismatches, 0);
    }

    #[test]
    fn gate2_audit_catches_nan_in_valid_row() {
        let inputs = sample_inputs();
        let mut output = compute_feature_set_v1(&inputs).unwrap();
        output.rows[60].nvda_rsi_14 = Some(f64::NAN);

        let report = audit_gate2(&inputs, &output);
        assert!(!report.passed);
        assert_eq!(report.feature_null_or_non_finite_count, 1);
    }
}

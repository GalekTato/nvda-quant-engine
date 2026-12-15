use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{LN_2, PI};

use chrono::{Datelike, Duration, NaiveDate, Weekday};
use shared_types::{
    EngineeredFeatureRow, FundamentalEvent, QuantError, RawMacroObservation, RawMarketBar, Result,
};

pub const FEATURE_SET_VERSION: &str = "v1.0";
pub const WARMUP_SESSIONS: usize = 50;
pub const TARGET_HORIZON_SESSIONS: usize = 5;

pub const ECOSYSTEM_TICKERS: [&str; 8] = [
    "TSM", "ASML", "AMD", "INTC", "MSFT", "META", "SOXX", "QQQ",
];

#[derive(Debug, Clone)]
pub struct FeatureInputs {
    pub market_bars: HashMap<String, Vec<RawMarketBar>>,
    pub macro_observations: Vec<RawMacroObservation>,
    pub fundamental_events: Vec<FundamentalEvent>,
}

#[derive(Debug, Clone, Default)]
pub struct ComputationStats {
    pub pit_macro_violations: usize,
    pub pit_fundamental_violations: usize,
    pub ticker_alignment_fallbacks: usize,
    pub eps_surprise_from_prior_year_proxy: usize,
    pub eps_surprise_from_consensus: usize,
    pub eps_surprise_zero_fallback: usize,
}

#[derive(Debug, Clone)]
pub struct FeatureComputationOutput {
    pub rows: Vec<EngineeredFeatureRow>,
    pub stats: ComputationStats,
}

#[derive(Debug, Clone, Copy)]
struct AdjustedOhlcv {
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
}

/// Computes the complete `v1.0` feature catalog and `t+5` targets aligned to NVDA trading sessions.
///
/// Strict guarantees:
/// - OHLC is split/dividend adjusted via `adj_close / close` before ATR and Garman-Klass calculations.
/// - Macroeconomics use strict Point-in-Time filtering (`release_date <= t`) with forward-fill.
/// - Fundamentals use strict Point-in-Time filtering (`filing_date <= t`); `days_to_next_earnings`
///   is estimated solely from past filings (`filing_date <= t`) to prevent any look-ahead bias.
/// - First 50 trading sessions (`i < 50`) are marked `is_valid_row = false`.
/// - Last 5 trading sessions (`i >= n - 5`) leave `target_*_5d = None`.
pub fn compute_feature_set_v1(inputs: &FeatureInputs) -> Result<FeatureComputationOutput> {
    let mut nvda_bars = inputs
        .market_bars
        .get("NVDA")
        .ok_or_else(|| QuantError::Validation("missing NVDA series in raw_market_ohlcv".into()))?
        .clone();

    nvda_bars.sort_by_key(|b| b.timestamp);
    if nvda_bars.is_empty() {
        return Err(QuantError::Validation(
            "NVDA series in raw_market_ohlcv is empty".into(),
        ));
    }

    let n = nvda_bars.len();
    let nvda_dates: Vec<NaiveDate> = nvda_bars
        .iter()
        .map(|b| b.timestamp.date_naive())
        .collect();

    let mut stats = ComputationStats::default();

    // 1. Split/dividend-adjusted NVDA OHLCV
    let nvda_adj: Vec<AdjustedOhlcv> = nvda_bars.iter().map(adjust_ohlcv).collect();
    let nvda_c: Vec<f64> = nvda_adj.iter().map(|b| b.close).collect();
    let nvda_v: Vec<f64> = nvda_adj.iter().map(|b| b.volume).collect();

    // Block A — Market & Technical NVDA (14 features)
    let nvda_log_ret_1d = compute_log_returns(&nvda_c, 1);
    let nvda_log_ret_5d = compute_log_returns(&nvda_c, 5);
    let nvda_log_ret_20d = compute_log_returns(&nvda_c, 20);
    let sma20 = compute_sma(&nvda_c, 20);
    let sma50 = compute_sma(&nvda_c, 50);
    let nvda_dist_sma20 = compute_dist_sma(&nvda_c, &sma20);
    let nvda_dist_sma50 = compute_dist_sma(&nvda_c, &sma50);
    let nvda_realized_vol_5d = compute_rolling_std_from_options(&nvda_log_ret_1d, 5);
    let nvda_realized_vol_20d = compute_rolling_std_from_options(&nvda_log_ret_1d, 20);
    let nvda_atr_norm_14d = compute_atr_norm_14d(&nvda_adj);
    let nvda_garman_klass_vol: Vec<Option<f64>> =
        nvda_adj.iter().map(compute_garman_klass_vol).collect();
    let nvda_rsi_14 = compute_rsi_14(&nvda_c);
    let (nvda_macd_line, nvda_macd_hist) = compute_macd_12_26_9(&nvda_c);
    let nvda_bb_pos_20 = compute_bollinger_pos(&nvda_c, &sma20, 20);
    let nvda_rel_vol_20d = compute_rel_vol(&nvda_v, 20);

    // Block B — Ecosystem & Indices (10 features)
    let mut aligned_closes: HashMap<&str, Vec<Option<f64>>> = HashMap::new();
    for ticker in ECOSYSTEM_TICKERS {
        let bars = inputs.market_bars.get(ticker).ok_or_else(|| {
            QuantError::Validation(format!("missing ticker {ticker} in raw_market_ohlcv"))
        })?;
        let (series, fallbacks) = align_ticker_adj_close(&nvda_dates, bars);
        stats.ticker_alignment_fallbacks += fallbacks;
        aligned_closes.insert(ticker, series);
    }

    let tsm_ret_5d = compute_log_returns_opt(&aligned_closes["TSM"], 5);
    let asml_ret_5d = compute_log_returns_opt(&aligned_closes["ASML"], 5);
    let amd_ret_5d = compute_log_returns_opt(&aligned_closes["AMD"], 5);
    let intc_ret_5d = compute_log_returns_opt(&aligned_closes["INTC"], 5);
    let msft_ret_5d = compute_log_returns_opt(&aligned_closes["MSFT"], 5);
    let meta_ret_5d = compute_log_returns_opt(&aligned_closes["META"], 5);
    let soxx_ret_5d = compute_log_returns_opt(&aligned_closes["SOXX"], 5);
    let qqq_ret_5d = compute_log_returns_opt(&aligned_closes["QQQ"], 5);

    let soxx_ret_1d = compute_log_returns_opt(&aligned_closes["SOXX"], 1);
    let qqq_ret_1d = compute_log_returns_opt(&aligned_closes["QQQ"], 1);
    let corr_nvda_soxx_20d = compute_rolling_corr(&nvda_log_ret_1d, &soxx_ret_1d, 20);
    let corr_nvda_qqq_20d = compute_rolling_corr(&nvda_log_ret_1d, &qqq_ret_1d, 20);

    // Block C — Macroeconomics Point-in-Time (release_date <= t)
    let (vix_level, vix_pit_v) = compute_pit_macro_level(&nvda_dates, &inputs.macro_observations, "VIX");
    let (us10y_level, dgs_pit_v) = compute_pit_macro_level(&nvda_dates, &inputs.macro_observations, "DGS10");
    let (fed_funds_rate, ff_pit_v) =
        compute_pit_macro_level(&nvda_dates, &inputs.macro_observations, "FEDFUNDS");
    let (cpi_yoy, cpi_pit_v) = compute_pit_cpi_yoy(&nvda_dates, &inputs.macro_observations);
    stats.pit_macro_violations += vix_pit_v + dgs_pit_v + ff_pit_v + cpi_pit_v;

    let vix_chg_5d = compute_pct_change_opt(&vix_level, 5);
    let us10y_chg_5d = compute_diff_opt(&us10y_level, 5);

    // Block D — Fundamentals & Calendar Point-in-Time (filing_date <= t)
    let fundamentals = compute_pit_fundamentals(&nvda_dates, &inputs.fundamental_events, &mut stats);

    // Targets (t+5)
    let (target_dir_5d, target_ret_5d, target_vol_5d) =
        compute_targets_5d(&nvda_c, &nvda_log_ret_1d);

    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let d = nvda_dates[i];
        let (dow_sin, dow_cos, month_sin, month_cos) = compute_calendar_cyclical(d);

        let mut row = EngineeredFeatureRow {
            timestamp: nvda_bars[i].timestamp,
            feature_set_version: FEATURE_SET_VERSION.to_string(),

            nvda_log_ret_1d: nvda_log_ret_1d[i],
            nvda_log_ret_5d: nvda_log_ret_5d[i],
            nvda_log_ret_20d: nvda_log_ret_20d[i],
            nvda_dist_sma20: nvda_dist_sma20[i],
            nvda_dist_sma50: nvda_dist_sma50[i],
            nvda_realized_vol_5d: nvda_realized_vol_5d[i],
            nvda_realized_vol_20d: nvda_realized_vol_20d[i],
            nvda_atr_norm_14d: nvda_atr_norm_14d[i],
            nvda_garman_klass_vol: nvda_garman_klass_vol[i],
            nvda_rsi_14: nvda_rsi_14[i],
            nvda_macd_line: nvda_macd_line[i],
            nvda_macd_hist: nvda_macd_hist[i],
            nvda_bb_pos_20: nvda_bb_pos_20[i],
            nvda_rel_vol_20d: nvda_rel_vol_20d[i],

            tsm_ret_5d: tsm_ret_5d[i],
            asml_ret_5d: asml_ret_5d[i],
            amd_ret_5d: amd_ret_5d[i],
            intc_ret_5d: intc_ret_5d[i],
            msft_ret_5d: msft_ret_5d[i],
            meta_ret_5d: meta_ret_5d[i],
            soxx_ret_5d: soxx_ret_5d[i],
            qqq_ret_5d: qqq_ret_5d[i],
            corr_nvda_soxx_20d: corr_nvda_soxx_20d[i],
            corr_nvda_qqq_20d: corr_nvda_qqq_20d[i],

            vix_level: vix_level[i],
            vix_chg_5d: vix_chg_5d[i],
            us10y_level: us10y_level[i],
            us10y_chg_5d: us10y_chg_5d[i],
            fed_funds_rate: fed_funds_rate[i],
            cpi_yoy: cpi_yoy[i],

            days_to_next_earnings: fundamentals.days_to_next[i],
            days_since_last_earnings: fundamentals.days_since_last[i],
            last_eps_surprise_pct: fundamentals.last_eps_surprise_pct[i],
            last_yoy_rev_growth: fundamentals.last_yoy_rev_growth[i],
            dow_sin: Some(dow_sin),
            dow_cos: Some(dow_cos),
            month_sin: Some(month_sin),
            month_cos: Some(month_cos),

            target_dir_5d: target_dir_5d[i],
            target_ret_5d: target_ret_5d[i],
            target_vol_5d: target_vol_5d[i],

            is_valid_row: false,
        };

        let is_tail = i + TARGET_HORIZON_SESSIONS >= n;
        row.is_valid_row = i >= WARMUP_SESSIONS
            && all_features_finite(&row)
            && (is_tail || all_targets_finite(&row));

        rows.push(row);
    }

    Ok(FeatureComputationOutput { rows, stats })
}

/// Returns true iff all 38 feature columns are present and finite.
pub fn all_features_finite(r: &EngineeredFeatureRow) -> bool {
    let floats = [
        r.nvda_log_ret_1d,
        r.nvda_log_ret_5d,
        r.nvda_log_ret_20d,
        r.nvda_dist_sma20,
        r.nvda_dist_sma50,
        r.nvda_realized_vol_5d,
        r.nvda_realized_vol_20d,
        r.nvda_atr_norm_14d,
        r.nvda_garman_klass_vol,
        r.nvda_rsi_14,
        r.nvda_macd_line,
        r.nvda_macd_hist,
        r.nvda_bb_pos_20,
        r.nvda_rel_vol_20d,
        r.tsm_ret_5d,
        r.asml_ret_5d,
        r.amd_ret_5d,
        r.intc_ret_5d,
        r.msft_ret_5d,
        r.meta_ret_5d,
        r.soxx_ret_5d,
        r.qqq_ret_5d,
        r.corr_nvda_soxx_20d,
        r.corr_nvda_qqq_20d,
        r.vix_level,
        r.vix_chg_5d,
        r.us10y_level,
        r.us10y_chg_5d,
        r.fed_funds_rate,
        r.cpi_yoy,
        r.last_eps_surprise_pct,
        r.last_yoy_rev_growth,
        r.dow_sin,
        r.dow_cos,
        r.month_sin,
        r.month_cos,
    ];

    floats.iter().all(|opt| matches!(opt, Some(v) if v.is_finite()))
        && r.days_to_next_earnings.is_some()
        && r.days_since_last_earnings.is_some()
}

/// Returns true iff all 3 target columns are present and valid.
pub fn all_targets_finite(r: &EngineeredFeatureRow) -> bool {
    matches!(r.target_dir_5d, Some(0 | 1))
        && matches!(r.target_ret_5d, Some(v) if v.is_finite())
        && matches!(r.target_vol_5d, Some(v) if v.is_finite() && v >= 0.0)
}

fn adjust_ohlcv(bar: &RawMarketBar) -> AdjustedOhlcv {
    let factor = if bar.close > 0.0 && bar.adj_close > 0.0 {
        bar.adj_close / bar.close
    } else {
        1.0
    };
    let open = bar.open * factor;
    let raw_high = bar.high * factor;
    let raw_low = bar.low * factor;
    let high = raw_high.max(raw_low);
    let low = raw_high.min(raw_low);

    AdjustedOhlcv {
        open,
        high,
        low,
        close: bar.adj_close,
        volume: bar.volume.max(0) as f64,
    }
}

fn compute_log_returns(prices: &[f64], lag: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; prices.len()];
    for i in lag..prices.len() {
        let p_curr = prices[i];
        let p_prev = prices[i - lag];
        if p_curr > 0.0 && p_prev > 0.0 {
            out[i] = Some((p_curr / p_prev).ln());
        }
    }
    out
}

fn compute_log_returns_opt(prices: &[Option<f64>], lag: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; prices.len()];
    for i in lag..prices.len() {
        if let (Some(p_curr), Some(p_prev)) = (prices[i], prices[i - lag]) {
            if p_curr > 0.0 && p_prev > 0.0 {
                out[i] = Some((p_curr / p_prev).ln());
            }
        }
    }
    out
}

fn compute_sma(values: &[f64], window: usize) -> Vec<Option<f64>> {
    let n = values.len();
    let mut out = vec![None; n];
    if window == 0 || n < window {
        return out;
    }
    let mut sum: f64 = values[..window].iter().sum();
    out[window - 1] = Some(sum / window as f64);
    for i in window..n {
        sum += values[i] - values[i - window];
        out[i] = Some(sum / window as f64);
    }
    out
}

fn compute_dist_sma(prices: &[f64], sma: &[Option<f64>]) -> Vec<Option<f64>> {
    prices
        .iter()
        .zip(sma.iter())
        .map(|(&p, &s_opt)| match s_opt {
            Some(s) if s > 0.0 => Some((p - s) / s),
            _ => None,
        })
        .collect()
}

fn sample_std(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let m = values.len() as f64;
    let mean = values.iter().sum::<f64>() / m;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m - 1.0);
    Some(var.max(0.0).sqrt())
}

fn compute_rolling_std_from_options(values: &[Option<f64>], window: usize) -> Vec<Option<f64>> {
    let n = values.len();
    let mut out = vec![None; n];
    if window < 2 || n < window {
        return out;
    }
    let mut buf = Vec::with_capacity(window);
    #[allow(clippy::needless_range_loop)]
    for i in (window - 1)..n {
        buf.clear();
        let mut ok = true;
        for &opt in &values[(i + 1 - window)..=i] {
            match opt {
                Some(v) if v.is_finite() => buf.push(v),
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            out[i] = sample_std(&buf);
        }
    }
    out
}

fn compute_atr_norm_14d(bars: &[AdjustedOhlcv]) -> Vec<Option<f64>> {
    const PERIOD: usize = 14;
    let n = bars.len();
    let mut out = vec![None; n];
    if n <= PERIOD {
        return out;
    }

    let mut tr = vec![0.0_f64; n];
    tr[0] = (bars[0].high - bars[0].low).max(0.0);
    for i in 1..n {
        let prev_c = bars[i - 1].close;
        let hl = (bars[i].high - bars[i].low).max(0.0);
        let hc = (bars[i].high - prev_c).abs();
        let lc = (bars[i].low - prev_c).abs();
        tr[i] = hl.max(hc).max(lc);
    }

    let mut atr = tr[1..=PERIOD].iter().sum::<f64>() / PERIOD as f64;
    if bars[PERIOD].close > 0.0 {
        out[PERIOD] = Some(atr / bars[PERIOD].close);
    }

    for i in (PERIOD + 1)..n {
        atr = (atr * (PERIOD - 1) as f64 + tr[i]) / PERIOD as f64;
        if bars[i].close > 0.0 {
            out[i] = Some(atr / bars[i].close);
        }
    }
    out
}

fn compute_garman_klass_vol(bar: &AdjustedOhlcv) -> Option<f64> {
    if bar.open <= 0.0 || bar.high <= 0.0 || bar.low <= 0.0 || bar.close <= 0.0 {
        return None;
    }
    let hl = (bar.high / bar.low).ln();
    let co = (bar.close / bar.open).ln();
    let variance = 0.5 * hl * hl - (2.0 * LN_2 - 1.0) * co * co;
    Some(variance.max(0.0).sqrt())
}

fn compute_rsi_14(prices: &[f64]) -> Vec<Option<f64>> {
    const PERIOD: usize = 14;
    let n = prices.len();
    let mut out = vec![None; n];
    if n <= PERIOD {
        return out;
    }

    let mut sum_gain = 0.0;
    let mut sum_loss = 0.0;
    for i in 1..=PERIOD {
        let delta = prices[i] - prices[i - 1];
        if delta > 0.0 {
            sum_gain += delta;
        } else {
            sum_loss += -delta;
        }
    }

    let mut avg_gain = sum_gain / PERIOD as f64;
    let mut avg_loss = sum_loss / PERIOD as f64;
    out[PERIOD] = Some(rsi_from_avgs(avg_gain, avg_loss));

    for i in (PERIOD + 1)..n {
        let delta = prices[i] - prices[i - 1];
        let gain = delta.max(0.0);
        let loss = (-delta).max(0.0);
        avg_gain = (avg_gain * (PERIOD - 1) as f64 + gain) / PERIOD as f64;
        avg_loss = (avg_loss * (PERIOD - 1) as f64 + loss) / PERIOD as f64;
        out[i] = Some(rsi_from_avgs(avg_gain, avg_loss));
    }
    out
}

fn rsi_from_avgs(avg_gain: f64, avg_loss: f64) -> f64 {
    if avg_loss == 0.0 && avg_gain == 0.0 {
        50.0
    } else if avg_loss == 0.0 {
        100.0
    } else {
        let rs = avg_gain / avg_loss;
        (100.0 - 100.0 / (1.0 + rs)).clamp(0.0, 100.0)
    }
}

fn compute_ema(values: &[f64], period: usize) -> Vec<Option<f64>> {
    let n = values.len();
    let mut out = vec![None; n];
    if period == 0 || n < period {
        return out;
    }
    let alpha = 2.0 / (period as f64 + 1.0);
    let mut ema = values[..period].iter().sum::<f64>() / period as f64;
    out[period - 1] = Some(ema);
    for i in period..n {
        ema = alpha * values[i] + (1.0 - alpha) * ema;
        out[i] = Some(ema);
    }
    out
}

fn compute_macd_12_26_9(prices: &[f64]) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
    let n = prices.len();
    let ema12 = compute_ema(prices, 12);
    let ema26 = compute_ema(prices, 26);

    let mut macd_line = vec![None; n];
    let mut valid_macd_indices = Vec::new();
    let mut valid_macd_vals = Vec::new();

    for i in 0..n {
        if let (Some(e12), Some(e26)) = (ema12[i], ema26[i]) {
            let m = e12 - e26;
            macd_line[i] = Some(m);
            valid_macd_indices.push(i);
            valid_macd_vals.push(m);
        }
    }

    let signal_vals = compute_ema(&valid_macd_vals, 9);
    let mut macd_hist = vec![None; n];
    for (idx_pos, &orig_i) in valid_macd_indices.iter().enumerate() {
        if let (Some(m), Some(sig)) = (macd_line[orig_i], signal_vals[idx_pos]) {
            macd_hist[orig_i] = Some(m - sig);
        }
    }

    (macd_line, macd_hist)
}

fn compute_bollinger_pos(prices: &[f64], sma: &[Option<f64>], window: usize) -> Vec<Option<f64>> {
    let n = prices.len();
    let mut out = vec![None; n];
    if window < 2 || n < window {
        return out;
    }
    #[allow(clippy::needless_range_loop)]
    for i in (window - 1)..n {
        if let Some(mean) = sma[i] {
            let slice = &prices[(i + 1 - window)..=i];
            if let Some(std) = sample_std(slice) {
                let pos = if std > 1e-12 {
                    (prices[i] - (mean - 2.0 * std)) / (4.0 * std)
                } else {
                    0.5
                };
                out[i] = Some(pos);
            }
        }
    }
    out
}

fn compute_rel_vol(volumes: &[f64], window: usize) -> Vec<Option<f64>> {
    let sma_v = compute_sma(volumes, window);
    volumes
        .iter()
        .zip(sma_v.iter())
        .map(|(&v, &avg_opt)| match avg_opt {
            Some(avg) if avg > 0.0 => Some(v / avg),
            _ => None,
        })
        .collect()
}

fn align_ticker_adj_close(
    nvda_dates: &[NaiveDate],
    bars: &[RawMarketBar],
) -> (Vec<Option<f64>>, usize) {
    let mut by_date: BTreeMap<NaiveDate, f64> = BTreeMap::new();
    for bar in bars {
        by_date.insert(bar.timestamp.date_naive(), bar.adj_close);
    }

    let mut out = Vec::with_capacity(nvda_dates.len());
    let mut fallbacks = 0_usize;
    for &d in nvda_dates {
        if let Some(&px) = by_date.get(&d) {
            out.push(Some(px));
        } else if let Some((_, &px)) = by_date.range(..=d).next_back() {
            // Strictly Point-in-Time forward-fill if an ecosystem ticker missed an NYSE session.
            fallbacks += 1;
            out.push(Some(px));
        } else {
            out.push(None);
        }
    }
    (out, fallbacks)
}

fn compute_rolling_corr(
    xs: &[Option<f64>],
    ys: &[Option<f64>],
    window: usize,
) -> Vec<Option<f64>> {
    let n = xs.len().min(ys.len());
    let mut out = vec![None; n];
    if window < 2 || n < window {
        return out;
    }

    let mut xbuf = Vec::with_capacity(window);
    let mut ybuf = Vec::with_capacity(window);
    #[allow(clippy::needless_range_loop)]
    for i in (window - 1)..n {
        xbuf.clear();
        ybuf.clear();
        let mut ok = true;
        for j in (i + 1 - window)..=i {
            match (xs[j], ys[j]) {
                (Some(x), Some(y)) if x.is_finite() && y.is_finite() => {
                    xbuf.push(x);
                    ybuf.push(y);
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let m = window as f64;
        let mean_x = xbuf.iter().sum::<f64>() / m;
        let mean_y = ybuf.iter().sum::<f64>() / m;
        let mut cov = 0.0;
        let mut var_x = 0.0;
        let mut var_y = 0.0;
        for k in 0..window {
            let dx = xbuf[k] - mean_x;
            let dy = ybuf[k] - mean_y;
            cov += dx * dy;
            var_x += dx * dx;
            var_y += dy * dy;
        }
        let denom = (var_x * var_y).sqrt();
        let corr = if denom > 1e-15 {
            (cov / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        out[i] = Some(corr);
    }
    out
}

fn compute_pit_macro_level(
    nvda_dates: &[NaiveDate],
    all_obs: &[RawMacroObservation],
    series_id: &str,
) -> (Vec<Option<f64>>, usize) {
    let mut series: Vec<&RawMacroObservation> = all_obs
        .iter()
        .filter(|o| o.series_id == series_id)
        .collect();
    series.sort_by_key(|o| (o.release_date, o.observation_date));

    let mut out = Vec::with_capacity(nvda_dates.len());
    let mut ptr = 0_usize;
    let mut best: Option<(NaiveDate, NaiveDate, f64)> = None;
    let mut pit_violations = 0_usize;

    for &t in nvda_dates {
        while ptr < series.len() && series[ptr].release_date <= t {
            let obs = series[ptr];
            if obs.release_date > t {
                pit_violations += 1;
            }
            let replace = match best {
                None => true,
                Some((best_obs_date, best_rel_date, _)) => {
                    (obs.observation_date, obs.release_date) >= (best_obs_date, best_rel_date)
                }
            };
            if replace {
                best = Some((obs.observation_date, obs.release_date, obs.value));
            }
            ptr += 1;
        }
        if let Some((_, best_rel_date, v)) = best {
            if best_rel_date > t {
                pit_violations += 1;
            }
            out.push(Some(v));
        } else {
            out.push(None);
        }
    }

    (out, pit_violations)
}

fn compute_pit_cpi_yoy(
    nvda_dates: &[NaiveDate],
    all_obs: &[RawMacroObservation],
) -> (Vec<Option<f64>>, usize) {
    let mut series: Vec<&RawMacroObservation> = all_obs
        .iter()
        .filter(|o| o.series_id == "CPIAUCSL")
        .collect();
    series.sort_by_key(|o| (o.release_date, o.observation_date));

    let mut out = Vec::with_capacity(nvda_dates.len());
    let mut ptr = 0_usize;
    // Map observation_date -> (latest release_date <= t, value)
    let mut vintages: BTreeMap<NaiveDate, (NaiveDate, f64)> = BTreeMap::new();
    let mut pit_violations = 0_usize;

    for &t in nvda_dates {
        while ptr < series.len() && series[ptr].release_date <= t {
            let obs = series[ptr];
            if obs.release_date > t {
                pit_violations += 1;
            }
            vintages
                .entry(obs.observation_date)
                .and_modify(|(rel, val)| {
                    if obs.release_date >= *rel {
                        *rel = obs.release_date;
                        *val = obs.value;
                    }
                })
                .or_insert((obs.release_date, obs.value));
            ptr += 1;
        }

        let yoy = vintages
            .iter()
            .next_back()
            .and_then(|(&d_curr, &(rel_curr, v_curr))| {
                if rel_curr > t {
                    pit_violations += 1;
                }
                let d_prev =
                    NaiveDate::from_ymd_opt(d_curr.year() - 1, d_curr.month(), d_curr.day())?;
                let v_prev = if let Some(&(rel_prev, v)) = vintages.get(&d_prev) {
                    if rel_prev > t {
                        pit_violations += 1;
                    }
                    Some(v)
                } else {
                    // Handle rare missing BLS/FRED monthly prints (e.g., 2025-10-01) strictly Point-in-Time
                    // by interpolating between bracketing prior-year observations already released (<= t).
                    let before = vintages.range(..d_prev).next_back();
                    let after = vintages
                        .range((std::ops::Bound::Excluded(d_prev), std::ops::Bound::Excluded(d_curr)))
                        .next();
                    match (before, after) {
                        (
                            Some((&d_lo, &(rel_lo, v_lo))),
                            Some((&d_hi, &(rel_hi, v_hi))),
                        ) if (d_prev - d_lo).num_days() <= 62 && (d_hi - d_prev).num_days() <= 62 =>
                        {
                            if rel_lo > t || rel_hi > t {
                                pit_violations += 1;
                            }
                            let span = (d_hi - d_lo).num_days() as f64;
                            let frac = (d_prev - d_lo).num_days() as f64 / span;
                            Some(v_lo + frac * (v_hi - v_lo))
                        }
                        _ => None,
                    }
                }?;

                if v_prev > 0.0 {
                    Some((v_curr / v_prev) - 1.0)
                } else {
                    None
                }
            })
            .or_else(|| out.last().copied().flatten());
        out.push(yoy);
    }

    (out, pit_violations)
}

fn compute_pct_change_opt(series: &[Option<f64>], lag: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; series.len()];
    for i in lag..series.len() {
        if let (Some(curr), Some(prev)) = (series[i], series[i - lag]) {
            if prev.abs() > 1e-12 {
                out[i] = Some((curr / prev) - 1.0);
            }
        }
    }
    out
}

fn compute_diff_opt(series: &[Option<f64>], lag: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; series.len()];
    for i in lag..series.len() {
        if let (Some(curr), Some(prev)) = (series[i], series[i - lag]) {
            out[i] = Some(curr - prev);
        }
    }
    out
}

struct FundamentalFeatureSeries {
    days_to_next: Vec<Option<i32>>,
    days_since_last: Vec<Option<i32>>,
    last_eps_surprise_pct: Vec<Option<f64>>,
    last_yoy_rev_growth: Vec<Option<f64>>,
}

fn compute_pit_fundamentals(
    nvda_dates: &[NaiveDate],
    all_events: &[FundamentalEvent],
    stats: &mut ComputationStats,
) -> FundamentalFeatureSeries {
    let mut events: Vec<&FundamentalEvent> = all_events
        .iter()
        .filter(|e| e.ticker == "NVDA")
        .collect();
    events.sort_by(|a, b| {
        a.filing_date
            .cmp(&b.filing_date)
            .then_with(|| a.period_end_date.cmp(&b.period_end_date))
            .then_with(|| a.fiscal_period.cmp(&b.fiscal_period))
    });

    let n = nvda_dates.len();
    let mut days_to_next = vec![None; n];
    let mut days_since_last = vec![None; n];
    let mut last_eps_surprise_pct = vec![None; n];
    let mut last_yoy_rev_growth = vec![None; n];

    let mut ptr = 0_usize;
    for (i, &t) in nvda_dates.iter().enumerate() {
        while ptr < events.len() && events[ptr].filing_date <= t {
            ptr += 1;
        }
        if ptr == 0 {
            continue;
        }
        let visible = &events[..ptr];
        let last_ev = visible[ptr - 1];
        if last_ev.filing_date > t {
            stats.pit_fundamental_violations += 1;
        }

        // Exact trading days elapsed since last filing_date <= t
        let since = if last_ev.filing_date >= nvda_dates[0] {
            let pub_idx = nvda_dates.partition_point(|&d| d < last_ev.filing_date);
            i.saturating_sub(pub_idx) as i32
        } else {
            let pre_calendar_bdays = count_weekdays_between(last_ev.filing_date, nvda_dates[0]);
            pre_calendar_bdays + i as i32
        };
        days_since_last[i] = Some(since.max(0));

        // Strictly Point-in-Time estimated business days to next filing (never peeks at filing_date > t)
        let est_cal_gap = estimate_pit_next_filing_gap_days(visible);
        let expected_next_date = last_ev.filing_date + Duration::days(est_cal_gap);
        let to_next = if expected_next_date > t {
            count_weekdays_between(t, expected_next_date)
        } else {
            0
        };
        days_to_next[i] = Some(to_next);

        let (eps_surprise, source_kind) = extract_pit_eps_surprise_pct(last_ev);
        match source_kind {
            EpsSurpriseSource::Consensus => stats.eps_surprise_from_consensus += 1,
            EpsSurpriseSource::PriorYearProxy => stats.eps_surprise_from_prior_year_proxy += 1,
            EpsSurpriseSource::ZeroFallback => stats.eps_surprise_zero_fallback += 1,
        }
        last_eps_surprise_pct[i] = Some(eps_surprise);
        last_yoy_rev_growth[i] = last_ev.yoy_rev_growth.filter(|v| v.is_finite());
    }

    FundamentalFeatureSeries {
        days_to_next,
        days_since_last,
        last_eps_surprise_pct,
        last_yoy_rev_growth,
    }
}

/// Estimates calendar days until the next filing using ONLY filings already released (`visible`).
///
/// Prefers the historical median gap from the same fiscal quarter transition (`k-4 -> k-3`,
/// `k-8 -> k-7`, `k-12 -> k-11`), falling back to recent consecutive filing gaps or 91 days.
fn estimate_pit_next_filing_gap_days(visible: &[&FundamentalEvent]) -> i64 {
    const DEFAULT_QUARTER_CAL_DAYS: i64 = 91;
    const MIN_GAP_DAYS: i64 = 60;
    const MAX_GAP_DAYS: i64 = 125;

    let k = visible.len() - 1;
    let mut seasonal_gaps = Vec::new();
    for step in [4_usize, 8, 12] {
        if k >= step {
            let prev_start = visible[k - step].filing_date;
            let prev_next = visible[k - step + 1].filing_date;
            let gap = (prev_next - prev_start).num_days();
            if gap > 0 {
                seasonal_gaps.push(gap);
            }
        }
    }

    let raw_gap = if !seasonal_gaps.is_empty() {
        median_i64(&mut seasonal_gaps)
    } else if visible.len() >= 2 {
        let start = visible.len().saturating_sub(5);
        let mut recent_gaps: Vec<i64> = visible[start..]
            .windows(2)
            .map(|w| (w[1].filing_date - w[0].filing_date).num_days())
            .filter(|&g| g > 0)
            .collect();
        if recent_gaps.is_empty() {
            DEFAULT_QUARTER_CAL_DAYS
        } else {
            median_i64(&mut recent_gaps)
        }
    } else {
        DEFAULT_QUARTER_CAL_DAYS
    };

    raw_gap.clamp(MIN_GAP_DAYS, MAX_GAP_DAYS)
}

fn median_i64(values: &mut [i64]) -> i64 {
    values.sort_unstable();
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2
    }
}

/// Counts weekdays (Mon–Fri) strictly after `start` up to and including `end`.
fn count_weekdays_between(start: NaiveDate, end: NaiveDate) -> i32 {
    if end <= start {
        return 0;
    }
    let mut count = 0_i32;
    let mut cursor = start + Duration::days(1);
    while cursor <= end {
        if !matches!(cursor.weekday(), Weekday::Sat | Weekday::Sun) {
            count += 1;
        }
        cursor += Duration::days(1);
    }
    count
}

enum EpsSurpriseSource {
    Consensus,
    PriorYearProxy,
    ZeroFallback,
}

/// Computes Point-in-Time EPS surprise percentage from a single released filing:
/// 1. Explicit consensus `eps_surprise_pct` if available.
/// 2. `(eps_actual - eps_estimate) / |eps_estimate|` if consensus estimate is available.
/// 3. Split-consistent Seasonal Random-Walk SUE proxy `(eps_actual - prior_year_eps) / |prior_year_eps|`
///    using `raw_payload["prior_year_eps"]` published in that exact SEC 10-Q/10-K filing.
/// 4. Neutral `0.0` fallback if none are available.
fn extract_pit_eps_surprise_pct(ev: &FundamentalEvent) -> (f64, EpsSurpriseSource) {
    if let Some(s) = ev.eps_surprise_pct {
        if s.is_finite() {
            return (s, EpsSurpriseSource::Consensus);
        }
    }
    if let (Some(actual), Some(est)) = (ev.eps_actual, ev.eps_estimate) {
        if actual.is_finite() && est.is_finite() && est.abs() > 1e-9 {
            return ((actual - est) / est.abs(), EpsSurpriseSource::Consensus);
        }
    }
    if let Some(actual) = ev.eps_actual {
        if let Some(prior) = ev.raw_payload.get("prior_year_eps").and_then(|v| v.as_f64()) {
            if actual.is_finite() && prior.is_finite() && prior.abs() > 1e-9 {
                return (
                    (actual - prior) / prior.abs(),
                    EpsSurpriseSource::PriorYearProxy,
                );
            }
        }
    }
    (0.0, EpsSurpriseSource::ZeroFallback)
}

fn compute_calendar_cyclical(date: NaiveDate) -> (f64, f64, f64, f64) {
    let dow = date.weekday().num_days_from_monday().min(4) as f64;
    let dow_angle = 2.0 * PI * dow / 5.0;
    let month_idx = (date.month() - 1) as f64;
    let month_angle = 2.0 * PI * month_idx / 12.0;
    (
        dow_angle.sin(),
        dow_angle.cos(),
        month_angle.sin(),
        month_angle.cos(),
    )
}

type Targets5d = (Vec<Option<i16>>, Vec<Option<f64>>, Vec<Option<f64>>);

fn compute_targets_5d(adj_close: &[f64], log_ret_1d: &[Option<f64>]) -> Targets5d {
    let n = adj_close.len();
    let mut target_dir = vec![None; n];
    let mut target_ret = vec![None; n];
    let mut target_vol = vec![None; n];

    if n <= TARGET_HORIZON_SESSIONS {
        return (target_dir, target_ret, target_vol);
    }

    for i in 0..(n - TARGET_HORIZON_SESSIONS) {
        let c_now = adj_close[i];
        let c_fut = adj_close[i + TARGET_HORIZON_SESSIONS];
        if c_now > 0.0 && c_fut > 0.0 {
            target_dir[i] = Some(if c_fut > c_now { 1 } else { 0 });
            target_ret[i] = Some((c_fut / c_now).ln());
        }

        let mut fwd_rets = Vec::with_capacity(TARGET_HORIZON_SESSIONS);
        let mut ok = true;
        for &val in &log_ret_1d[(i + 1)..=(i + TARGET_HORIZON_SESSIONS)] {
            match val {
                Some(r) if r.is_finite() => fwd_rets.push(r),
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            target_vol[i] = sample_std(&fwd_rets);
        }
    }

    (target_dir, target_ret, target_vol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{TimeZone, Utc};
    use serde_json::json;

    #[allow(clippy::too_many_arguments)]
    fn make_bar(date: NaiveDate, ticker: &str, open: f64, high: f64, low: f64, close: f64, adj_close: f64, vol: i64) -> RawMarketBar {
        let ts = Utc
            .from_utc_datetime(&date.and_hms_opt(21, 0, 0).unwrap());
        RawMarketBar {
            timestamp: ts,
            ticker: ticker.to_string(),
            open,
            high,
            low,
            close,
            volume: vol,
            adj_close,
            source: "test".to_string(),
        }
    }

    fn build_synthetic_inputs(n_days: usize) -> FeatureInputs {
        let mut dates = Vec::with_capacity(n_days);
        let mut d = NaiveDate::from_ymd_opt(2020, 1, 2).unwrap();
        while dates.len() < n_days {
            if !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) {
                dates.push(d);
            }
            d += Duration::days(1);
        }

        let mut market_bars: HashMap<String, Vec<RawMarketBar>> = HashMap::new();
        let all_tickers = ["NVDA", "TSM", "ASML", "AMD", "INTC", "MSFT", "META", "SOXX", "QQQ"];
        for (t_idx, ticker) in all_tickers.iter().enumerate() {
            let mut bars = Vec::with_capacity(n_days);
            for (i, &dt) in dates.iter().enumerate() {
                let base = 100.0 + (i as f64) * (0.4 + 0.05 * t_idx as f64) + ((i % 7) as f64) * 0.6;
                // Simulate a 4:1 unadjusted close split halfway through NVDA while adj_close stays smooth
                let split_mult = if *ticker == "NVDA" && i < n_days / 2 { 4.0 } else { 1.0 };
                let adj_c = base;
                let close = adj_c * split_mult;
                let open = (adj_c * 0.995) * split_mult;
                let high = (adj_c * 1.015) * split_mult;
                let low = (adj_c * 0.985) * split_mult;
                bars.push(make_bar(dt, ticker, open, high, low, close, adj_c, 1_000_000 + (i as i64) * 1_000));
            }
            market_bars.insert((*ticker).to_string(), bars);
        }

        let mut macro_observations = Vec::new();
        // Historical CPI for 12-month YoY lookup
        for m in 1..=12 {
            let obs_2018 = NaiveDate::from_ymd_opt(2018, m, 1).unwrap();
            let obs_2019 = NaiveDate::from_ymd_opt(2019, m, 1).unwrap();
            let obs_2020 = NaiveDate::from_ymd_opt(2020, m, 1).unwrap();
            macro_observations.push(RawMacroObservation {
                observation_date: obs_2018,
                series_id: "CPIAUCSL".into(),
                value: 250.0 + m as f64 * 0.3,
                release_date: obs_2018 + Duration::days(40),
                source: "fred_alfred".into(),
            });
            macro_observations.push(RawMacroObservation {
                observation_date: obs_2019,
                series_id: "CPIAUCSL".into(),
                value: 255.0 + m as f64 * 0.35,
                release_date: obs_2019 + Duration::days(40),
                source: "fred_alfred".into(),
            });
            macro_observations.push(RawMacroObservation {
                observation_date: obs_2020,
                series_id: "CPIAUCSL".into(),
                value: 260.0 + m as f64 * 0.4,
                release_date: obs_2020 + Duration::days(40),
                source: "fred_alfred".into(),
            });
        }
        macro_observations.push(RawMacroObservation {
            observation_date: NaiveDate::from_ymd_opt(2019, 11, 1).unwrap(),
            series_id: "FEDFUNDS".into(),
            value: 1.55,
            release_date: NaiveDate::from_ymd_opt(2019, 12, 2).unwrap(),
            source: "fred_alfred".into(),
        });
        for (i, &dt) in dates.iter().enumerate() {
            macro_observations.push(RawMacroObservation {
                observation_date: dt,
                series_id: "VIX".into(),
                value: 15.0 + (i % 10) as f64 * 0.5,
                release_date: dt,
                source: "yahoo_vix".into(),
            });
            macro_observations.push(RawMacroObservation {
                observation_date: dt,
                series_id: "DGS10".into(),
                value: 1.8 + (i % 15) as f64 * 0.02,
                release_date: dt,
                source: "fred_alfred".into(),
            });
        }

        let fundamental_events = vec![
            FundamentalEvent {
                ticker: "NVDA".into(),
                event_type: "10-Q".into(),
                fiscal_period: "FY2019Q3".into(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2018, 10, 28).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2018, 11, 15).unwrap(),
                eps_actual: Some(1.97),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(3_181_000_000.0),
                yoy_rev_growth: Some(0.20),
                source: "sec_edgar".into(),
                raw_payload: json!({ "prior_year_eps": 1.33 }),
            },
            FundamentalEvent {
                ticker: "NVDA".into(),
                event_type: "10-K".into(),
                fiscal_period: "FY2019FY".into(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2019, 1, 27).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2019, 2, 21).unwrap(),
                eps_actual: Some(6.63),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(11_716_000_000.0),
                yoy_rev_growth: Some(0.21),
                source: "sec_edgar".into(),
                raw_payload: json!({ "prior_year_eps": 4.82 }),
            },
            FundamentalEvent {
                ticker: "NVDA".into(),
                event_type: "10-Q".into(),
                fiscal_period: "FY2020Q1".into(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2019, 4, 28).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2019, 5, 16).unwrap(),
                eps_actual: Some(0.64),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(2_220_000_000.0),
                yoy_rev_growth: Some(-0.31),
                source: "sec_edgar".into(),
                raw_payload: json!({ "prior_year_eps": 1.98 }),
            },
            FundamentalEvent {
                ticker: "NVDA".into(),
                event_type: "10-Q".into(),
                fiscal_period: "FY2020Q2".into(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2019, 7, 28).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2019, 8, 15).unwrap(),
                eps_actual: Some(0.90),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(2_579_000_000.0),
                yoy_rev_growth: Some(-0.17),
                source: "sec_edgar".into(),
                raw_payload: json!({ "prior_year_eps": 1.76 }),
            },
            FundamentalEvent {
                ticker: "NVDA".into(),
                event_type: "10-Q".into(),
                fiscal_period: "FY2020Q3".into(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2019, 10, 27).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2019, 11, 14).unwrap(),
                eps_actual: Some(1.45),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(3_014_000_000.0),
                yoy_rev_growth: Some(-0.05),
                source: "sec_edgar".into(),
                raw_payload: json!({ "prior_year_eps": 1.97 }),
            },
            FundamentalEvent {
                ticker: "NVDA".into(),
                event_type: "10-K".into(),
                fiscal_period: "FY2020FY".into(),
                period_end_date: Some(NaiveDate::from_ymd_opt(2020, 1, 26).unwrap()),
                filing_date: NaiveDate::from_ymd_opt(2020, 2, 20).unwrap(),
                eps_actual: Some(4.52),
                eps_estimate: None,
                eps_surprise_pct: None,
                revenue: Some(10_918_000_000.0),
                yoy_rev_growth: Some(-0.07),
                source: "sec_edgar".into(),
                raw_payload: json!({ "prior_year_eps": 6.63 }),
            },
        ];

        FeatureInputs {
            market_bars,
            macro_observations,
            fundamental_events,
        }
    }

    #[test]
    fn split_adjusted_ohlc_prevents_atr_and_gk_spikes() {
        let inputs = build_synthetic_inputs(100);
        let out = compute_feature_set_v1(&inputs).unwrap();

        // Across the synthetic 4:1 split boundary at index 50, ATR_norm and GK must remain smooth (< 0.05)
        for row in &out.rows[WARMUP_SESSIONS..] {
            let atr = row.nvda_atr_norm_14d.unwrap();
            let gk = row.nvda_garman_klass_vol.unwrap();
            assert!(atr < 0.05, "unexpected split spike in ATR_norm: {atr}");
            assert!(gk < 0.05, "unexpected split spike in Garman-Klass: {gk}");
        }
    }

    #[test]
    fn warmup_and_last_five_tail_targets_handled_strictly() {
        let inputs = build_synthetic_inputs(80);
        let out = compute_feature_set_v1(&inputs).unwrap();

        for i in 0..WARMUP_SESSIONS {
            assert!(!out.rows[i].is_valid_row, "row {i} must be warm-up invalid");
        }
        for i in WARMUP_SESSIONS..75 {
            assert!(out.rows[i].is_valid_row, "row {i} must be valid");
            assert!(all_features_finite(&out.rows[i]));
            assert!(all_targets_finite(&out.rows[i]));
        }
        for i in 75..80 {
            assert!(out.rows[i].is_valid_row, "tail row {i} must remain valid for inference");
            assert!(all_features_finite(&out.rows[i]));
            assert!(out.rows[i].target_dir_5d.is_none());
            assert!(out.rows[i].target_ret_5d.is_none());
            assert!(out.rows[i].target_vol_5d.is_none());
        }
    }

    #[test]
    fn days_to_next_earnings_and_macro_have_zero_lookahead() {
        let full_inputs = build_synthetic_inputs(90);
        let full_out = compute_feature_set_v1(&full_inputs).unwrap();

        // Pick a date BEFORE the 2020-02-20 10-K filing and truncate ALL future data
        let check_idx = 20;
        let cutoff = full_out.rows[check_idx].timestamp.date_naive();

        let mut truncated = full_inputs.clone();
        for bars in truncated.market_bars.values_mut() {
            bars.retain(|b| b.timestamp.date_naive() <= cutoff);
        }
        truncated
            .macro_observations
            .retain(|o| o.release_date <= cutoff);
        truncated
            .fundamental_events
            .retain(|e| e.filing_date <= cutoff);

        let trunc_out = compute_feature_set_v1(&truncated).unwrap();
        let full_row = &full_out.rows[check_idx];
        let trunc_row = &trunc_out.rows[check_idx];

        assert_eq!(full_row.days_to_next_earnings, trunc_row.days_to_next_earnings);
        assert_eq!(full_row.days_since_last_earnings, trunc_row.days_since_last_earnings);
        assert_eq!(full_row.last_eps_surprise_pct, trunc_row.last_eps_surprise_pct);
        assert_eq!(full_row.last_yoy_rev_growth, trunc_row.last_yoy_rev_growth);
        assert_eq!(full_row.cpi_yoy, trunc_row.cpi_yoy);
        assert_eq!(full_row.vix_level, trunc_row.vix_level);
        assert_eq!(full_row.us10y_level, trunc_row.us10y_level);
        assert_eq!(full_row.fed_funds_rate, trunc_row.fed_funds_rate);
    }

    #[test]
    fn pit_cpi_yoy_handles_missing_prior_year_month_without_lookahead() {
        let obs = vec![
            RawMacroObservation {
                observation_date: NaiveDate::from_ymd_opt(2025, 9, 1).unwrap(),
                series_id: "CPIAUCSL".into(),
                value: 324.245,
                release_date: NaiveDate::from_ymd_opt(2025, 10, 24).unwrap(),
                source: "fred_alfred".into(),
            },
            // 2025-10-01 intentionally missing (mirrors BLS Oct 2025 gap)
            RawMacroObservation {
                observation_date: NaiveDate::from_ymd_opt(2025, 11, 1).unwrap(),
                series_id: "CPIAUCSL".into(),
                value: 325.063,
                release_date: NaiveDate::from_ymd_opt(2025, 12, 18).unwrap(),
                source: "fred_alfred".into(),
            },
            RawMacroObservation {
                observation_date: NaiveDate::from_ymd_opt(2026, 10, 1).unwrap(),
                series_id: "CPIAUCSL".into(),
                value: 337.476,
                release_date: NaiveDate::from_ymd_opt(2026, 11, 10).unwrap(),
                source: "fred_alfred".into(),
            },
        ];
        let dates = vec![NaiveDate::from_ymd_opt(2026, 11, 12).unwrap()];
        let (yoy, pit_v) = compute_pit_cpi_yoy(&dates, &obs);
        assert_eq!(pit_v, 0);
        let val = yoy[0].expect("cpi_yoy should interpolate missing prior-year month");
        assert!(val > 0.035 && val < 0.045, "unexpected cpi_yoy: {val}");
    }
}

use std::collections::BTreeMap;
use std::time::Duration;

use chrono::{Days, NaiveDate};
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, USER_AGENT};
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use shared_types::{QuantError, RawMacroObservation, Result};
use tokio::time::sleep;
use tracing::{debug, warn};

use crate::provider::parse_yahoo_chart_json;

pub const FRED_SERIES_DGS10: &str = "DGS10";
pub const FRED_SERIES_FEDFUNDS: &str = "FEDFUNDS";
pub const FRED_SERIES_CPIAUCSL: &str = "CPIAUCSL";
pub const SERIES_VIX: &str = "VIX";

/// Default macro series required by DATA_CONTRACTS.md (Section 1.C).
pub const DEFAULT_FRED_SERIES: [&str; 3] = [
    FRED_SERIES_DGS10,
    FRED_SERIES_FEDFUNDS,
    FRED_SERIES_CPIAUCSL,
];

#[derive(Debug, Clone)]
pub struct MacroDataClient {
    http: Client,
    fred_api_key: Option<String>,
    max_retries: u32,
}

impl MacroDataClient {
    pub fn new(
        user_agent: &str,
        fred_api_key: Option<String>,
        timeout_secs: u64,
        max_retries: u32,
    ) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(
            USER_AGENT,
            HeaderValue::from_str(user_agent)
                .map_err(|e| QuantError::Config(format!("invalid User-Agent header: {e}")))?,
        );
        headers.insert(
            ACCEPT,
            HeaderValue::from_static("application/json, text/plain, */*"),
        );

        let http = Client::builder()
            .default_headers(headers)
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .map_err(|e| QuantError::Config(format!("failed to build macro HTTP client: {e}")))?;

        Ok(Self {
            http,
            fred_api_key,
            max_retries,
        })
    }

    async fn get_text_with_backoff(&self, provider: &str, url: &str) -> Result<String> {
        let mut last_error = String::new();

        for attempt in 0..=self.max_retries {
            if attempt > 0 {
                let backoff_ms = 1_000_u64.saturating_mul(1_u64 << (attempt - 1).min(5));
                warn!(
                    provider,
                    attempt,
                    backoff_ms,
                    "Retrying macro HTTP request with exponential backoff"
                );
                sleep(Duration::from_millis(backoff_ms)).await;
            }

            match self.http.get(url).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        return resp.text().await.map_err(|e| QuantError::Provider {
                            provider: provider.to_string(),
                            message: format!("failed reading response body: {e}"),
                        });
                    }

                    let retryable = status == StatusCode::TOO_MANY_REQUESTS
                        || status == StatusCode::REQUEST_TIMEOUT
                        || status.is_server_error();

                    last_error = format!("HTTP {status} for {provider}");
                    if !retryable {
                        let body_snippet = resp.text().await.unwrap_or_default();
                        return Err(QuantError::Provider {
                            provider: provider.to_string(),
                            message: format!("{last_error}: {body_snippet}"),
                        });
                    }
                    warn!(provider, %status, attempt, "Retryable HTTP status received");
                }
                Err(err) => {
                    last_error = format!("network error: {err}");
                    warn!(provider, error = %err, attempt, "Transient HTTP error");
                }
            }
        }

        Err(QuantError::Provider {
            provider: provider.to_string(),
            message: format!("exhausted retries ({}): {last_error}", self.max_retries),
        })
    }

    /// Fetches a FRED series using ALFRED vintage history (`output_type=1`,
    /// `realtime_start`..=`realtime_end`) so `release_date` strictly reflects
    /// the true historical publication/revision date rather than `observation_date`.
    pub async fn fetch_fred_series_pit(
        &self,
        series_id: &str,
        start_date: NaiveDate,
        end_date: NaiveDate,
    ) -> Result<Vec<RawMacroObservation>> {
        let api_key = self.fred_api_key.as_deref().ok_or_else(|| {
            QuantError::Config(
                "FRED_API_KEY is required in .env to fetch Point-in-Time ALFRED vintages".into(),
            )
        })?;

        // Pull extra lookback for monthly series (e.g. CPI YoY needs >= 12 months prior to start_date).
        let lookback_days = match series_id {
            FRED_SERIES_CPIAUCSL => 430,
            FRED_SERIES_FEDFUNDS => 90,
            _ => 30,
        };
        let obs_start = start_date
            .checked_sub_days(Days::new(lookback_days))
            .unwrap_or(start_date);

        // FRED caps JSON ALFRED responses at 2,000 vintage dates per request (daily series like
        // DGS10 exceed 2,000 vintages over >8 years). Chunk the real-time window into 5-year
        // slices (~1,250 business days) and deduplicate boundary carry-over snapshots.
        const CHUNK_DAYS: u64 = 365 * 5;
        let mut all_observations: Vec<RawMacroObservation> = Vec::new();
        let mut latest_val_by_obs: BTreeMap<NaiveDate, f64> = BTreeMap::new();

        let mut chunk_start = obs_start;
        let mut chunk_idx = 0_usize;

        while chunk_start <= end_date {
            if chunk_idx > 0 {
                sleep(Duration::from_millis(300)).await;
            }

            let next_chunk_end = chunk_start
                .checked_add_days(Days::new(CHUNK_DAYS))
                .unwrap_or(end_date);
            let is_last_chunk = next_chunk_end >= end_date;

            // FRED validates realtime_end against US Central Time; using 9999-12-31 on the final
            // slice avoids UTC/CT boundary 400 errors, and we enforce `release_date <= end_date` locally.
            let realtime_end_str = if is_last_chunk {
                "9999-12-31".to_string()
            } else {
                next_chunk_end.to_string()
            };

            let url = format!(
                "https://api.stlouisfed.org/fred/series/observations?series_id={series_id}&api_key={api_key}&file_type=json&observation_start={obs_start}&observation_end={end_date}&realtime_start={chunk_start}&realtime_end={realtime_end_str}&output_type=1"
            );
            debug!(
                series_id,
                chunk_idx,
                %chunk_start,
                %realtime_end_str,
                "Requesting FRED ALFRED Point-in-Time vintage slice"
            );

            let body = self.get_text_with_backoff("fred_alfred", &url).await?;
            let chunk_obs = parse_fred_observations_json(series_id, &body)?;

            for obs in chunk_obs {
                if obs.release_date > end_date {
                    continue;
                }
                // On subsequent slices, FRED emits a carry-over snapshot at `realtime_start == chunk_start`
                // for already-published observations. Skip if unchanged from the prior slice.
                if chunk_idx > 0 && obs.release_date == chunk_start {
                    if let Some(&prev_val) = latest_val_by_obs.get(&obs.observation_date) {
                        if (prev_val - obs.value).abs() <= 1e-12 {
                            continue;
                        }
                    }
                }
                latest_val_by_obs.insert(obs.observation_date, obs.value);
                all_observations.push(obs);
            }

            if is_last_chunk {
                break;
            }
            chunk_start = next_chunk_end.succ_opt().unwrap_or(end_date);
            chunk_idx += 1;
        }

        Ok(all_observations)
    }

    /// Fetches daily VIX close (`^VIX`) from Yahoo Finance (`release_date == observation_date`
    /// since VIX is a live market close index), falling back to FRED `VIXCLS` if Yahoo fails.
    pub async fn fetch_vix(
        &self,
        start_date: NaiveDate,
        end_date: NaiveDate,
    ) -> Result<Vec<RawMacroObservation>> {
        match self.fetch_vix_yahoo(start_date, end_date).await {
            Ok(obs) if !obs.is_empty() => Ok(obs),
            Ok(_) => {
                warn!("Yahoo Finance returned 0 VIX observations; falling back to FRED VIXCLS");
                self.fetch_vix_fred_fallback(start_date, end_date).await
            }
            Err(err) => {
                warn!(error = %err, "Yahoo Finance VIX failed; falling back to FRED VIXCLS");
                self.fetch_vix_fred_fallback(start_date, end_date).await
            }
        }
    }

    async fn fetch_vix_yahoo(
        &self,
        start_date: NaiveDate,
        end_date: NaiveDate,
    ) -> Result<Vec<RawMacroObservation>> {
        let period1 = start_date
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| QuantError::Parse("invalid VIX start date".into()))?
            .and_utc()
            .timestamp();
        let period2 = end_date
            .succ_opt()
            .unwrap_or(end_date)
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| QuantError::Parse("invalid VIX end date".into()))?
            .and_utc()
            .timestamp();

        let url = format!(
            "https://query1.finance.yahoo.com/v8/finance/chart/%5EVIX?period1={period1}&period2={period2}&interval=1d&includeAdjustedClose=true"
        );
        debug!(%url, "Requesting daily VIX from Yahoo Finance");

        let body = self.get_text_with_backoff("yahoo_vix", &url).await?;
        let bars = parse_yahoo_chart_json(SERIES_VIX, &body)?;

        Ok(bars
            .into_iter()
            .map(|bar| {
                let obs_date = bar.timestamp.date_naive();
                RawMacroObservation {
                    observation_date: obs_date,
                    series_id: SERIES_VIX.to_string(),
                    value: bar.close,
                    release_date: obs_date,
                    source: "yahoo_finance".to_string(),
                }
            })
            .collect())
    }

    async fn fetch_vix_fred_fallback(
        &self,
        start_date: NaiveDate,
        end_date: NaiveDate,
    ) -> Result<Vec<RawMacroObservation>> {
        let mut obs = self
            .fetch_fred_series_pit("VIXCLS", start_date, end_date)
            .await?;
        for row in &mut obs {
            row.series_id = SERIES_VIX.to_string();
        }
        Ok(obs)
    }
}

#[derive(Debug, Deserialize)]
struct FredObservationsResponse {
    observations: Option<Vec<FredObservationRow>>,
    error_code: Option<i64>,
    error_message: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FredObservationRow {
    realtime_start: String,
    date: String,
    value: String,
}

pub fn parse_fred_observations_json(
    series_id: &str,
    body: &str,
) -> Result<Vec<RawMacroObservation>> {
    let parsed: FredObservationsResponse = serde_json::from_str(body).map_err(|e| {
        QuantError::Parse(format!("failed parsing FRED JSON for {series_id}: {e}"))
    })?;

    if let Some(code) = parsed.error_code {
        return Err(QuantError::Provider {
            provider: "fred_alfred".to_string(),
            message: format!(
                "FRED API error {code} for {series_id}: {}",
                parsed.error_message.unwrap_or_default()
            ),
        });
    }

    let rows = parsed.observations.ok_or_else(|| {
        QuantError::Parse(format!("FRED JSON missing observations array for {series_id}"))
    })?;

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let val_str = row.value.trim();
        // FRED represents holidays / missing observations as "."
        if val_str.is_empty() || val_str == "." {
            continue;
        }

        let value = val_str.parse::<f64>().map_err(|e| {
            QuantError::Parse(format!(
                "invalid FRED numeric value '{val_str}' for {series_id} on {}: {e}",
                row.date
            ))
        })?;

        let observation_date = NaiveDate::parse_from_str(&row.date, "%Y-%m-%d").map_err(|e| {
            QuantError::Parse(format!(
                "invalid FRED observation date '{}' for {series_id}: {e}",
                row.date
            ))
        })?;

        let release_date =
            NaiveDate::parse_from_str(&row.realtime_start, "%Y-%m-%d").map_err(|e| {
                QuantError::Parse(format!(
                    "invalid FRED realtime_start '{}' for {series_id}: {e}",
                    row.realtime_start
                ))
            })?;

        out.push(RawMacroObservation {
            observation_date,
            series_id: series_id.to_string(),
            value,
            release_date,
            source: "fred_alfred".to_string(),
        });
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fred_alfred_vintages_and_skips_missing_dots() {
        let sample = r#"{
            "realtime_start": "2024-01-01",
            "realtime_end": "2025-03-01",
            "observations": [
                {
                    "realtime_start": "2024-02-13",
                    "realtime_end": "2025-02-11",
                    "date": "2024-01-01",
                    "value": "309.685"
                },
                {
                    "realtime_start": "2025-02-12",
                    "realtime_end": "9999-12-31",
                    "date": "2024-01-01",
                    "value": "309.794"
                },
                {
                    "realtime_start": "2024-03-12",
                    "realtime_end": "9999-12-31",
                    "date": "2024-02-01",
                    "value": "."
                }
            ]
        }"#;

        let obs = parse_fred_observations_json("CPIAUCSL", sample).expect("FRED parse should pass");
        assert_eq!(obs.len(), 2);
        assert_eq!(
            obs[0].observation_date,
            NaiveDate::from_ymd_opt(2024, 1, 1).unwrap()
        );
        assert_eq!(
            obs[0].release_date,
            NaiveDate::from_ymd_opt(2024, 2, 13).unwrap()
        );
        assert_eq!(obs[0].value, 309.685);
        assert!(obs[0].release_date > obs[0].observation_date);

        assert_eq!(
            obs[1].release_date,
            NaiveDate::from_ymd_opt(2025, 2, 12).unwrap()
        );
        assert_eq!(obs[1].value, 309.794);
    }
}

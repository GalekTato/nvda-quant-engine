use std::time::Duration;

use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use clap::ValueEnum;
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, ACCEPT_LANGUAGE, USER_AGENT};
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use shared_types::{QuantError, RawMarketBar, Result};
use tokio::time::sleep;
use tracing::{debug, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProviderMode {
    Auto,
    Yahoo,
    Stooq,
}

#[derive(Debug, Clone)]
pub struct MarketDataClient {
    http: Client,
    max_retries: u32,
}

impl MarketDataClient {
    pub fn new(user_agent: &str, timeout_secs: u64, max_retries: u32) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(
            USER_AGENT,
            HeaderValue::from_str(user_agent)
                .map_err(|e| QuantError::Config(format!("invalid User-Agent header: {e}")))?,
        );
        headers.insert(
            ACCEPT,
            HeaderValue::from_static("application/json, text/csv, text/plain, */*"),
        );
        headers.insert(ACCEPT_LANGUAGE, HeaderValue::from_static("en-US,en;q=0.9"));

        let http = Client::builder()
            .default_headers(headers)
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .map_err(|e| QuantError::Config(format!("failed to build HTTP client: {e}")))?;

        Ok(Self { http, max_retries })
    }

    pub async fn fetch_daily_bars(
        &self,
        ticker: &str,
        start: NaiveDate,
        end: NaiveDate,
        mode: ProviderMode,
    ) -> Result<Vec<RawMarketBar>> {
        match mode {
            ProviderMode::Yahoo => self.fetch_yahoo(ticker, start, end).await,
            ProviderMode::Stooq => self.fetch_stooq(ticker, start, end).await,
            ProviderMode::Auto => match self.fetch_yahoo(ticker, start, end).await {
                Ok(bars) if !bars.is_empty() => Ok(bars),
                Ok(_) => {
                    warn!(ticker, "Yahoo Finance returned 0 bars; falling back to Stooq");
                    self.fetch_stooq(ticker, start, end).await
                }
                Err(yahoo_err) => {
                    warn!(
                        ticker,
                        error = %yahoo_err,
                        "Yahoo Finance failed; falling back to Stooq"
                    );
                    self.fetch_stooq(ticker, start, end).await
                }
            },
        }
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
                    "Retrying HTTP request with exponential backoff"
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

                    last_error = format!("HTTP {status} for {url}");
                    if !retryable {
                        return Err(QuantError::Provider {
                            provider: provider.to_string(),
                            message: last_error,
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

    async fn fetch_yahoo(
        &self,
        ticker: &str,
        start: NaiveDate,
        end: NaiveDate,
    ) -> Result<Vec<RawMarketBar>> {
        let period1 = start
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| QuantError::Parse("invalid start date".into()))?
            .and_utc()
            .timestamp();
        let period2 = end
            .succ_opt()
            .unwrap_or(end)
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| QuantError::Parse("invalid end date".into()))?
            .and_utc()
            .timestamp();

        let url = format!(
            "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={period1}&period2={period2}&interval=1d&events=div,splits&includeAdjustedClose=true"
        );
        debug!(ticker, %url, "Requesting daily bars from Yahoo Finance");

        let body = self.get_text_with_backoff("yahoo_finance", &url).await?;
        parse_yahoo_chart_json(ticker, &body)
    }

    async fn fetch_stooq(
        &self,
        ticker: &str,
        start: NaiveDate,
        end: NaiveDate,
    ) -> Result<Vec<RawMarketBar>> {
        let symbol = format!("{}.us", ticker.to_ascii_lowercase());
        let d1 = start.format("%Y%m%d");
        let d2 = end.format("%Y%m%d");
        let url = format!("https://stooq.com/q/d/l/?s={symbol}&d1={d1}&d2={d2}&i=d");
        debug!(ticker, %url, "Requesting daily bars from Stooq");

        let body = self.get_text_with_backoff("stooq", &url).await?;
        parse_stooq_csv(ticker, &body)
    }
}

#[derive(Debug, Deserialize)]
struct YahooChartResponse {
    chart: YahooChartPayload,
}

#[derive(Debug, Deserialize)]
struct YahooChartPayload {
    result: Option<Vec<YahooChartResult>>,
    error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct YahooChartResult {
    timestamp: Option<Vec<i64>>,
    indicators: YahooIndicators,
}

#[derive(Debug, Deserialize)]
struct YahooIndicators {
    quote: Vec<YahooQuote>,
    adjclose: Option<Vec<YahooAdjClose>>,
}

#[derive(Debug, Deserialize)]
struct YahooQuote {
    open: Option<Vec<Option<f64>>>,
    high: Option<Vec<Option<f64>>>,
    low: Option<Vec<Option<f64>>>,
    close: Option<Vec<Option<f64>>>,
    volume: Option<Vec<Option<i64>>>,
}

#[derive(Debug, Deserialize)]
struct YahooAdjClose {
    adjclose: Option<Vec<Option<f64>>>,
}

pub fn normalize_trading_date(ts: DateTime<Utc>) -> DateTime<Utc> {
    ts.date_naive()
        .and_hms_opt(0, 0, 0)
        .expect("00:00:00 is always valid")
        .and_utc()
}

pub fn parse_yahoo_chart_json(ticker: &str, body: &str) -> Result<Vec<RawMarketBar>> {
    let parsed: YahooChartResponse = serde_json::from_str(body)
        .map_err(|e| QuantError::Parse(format!("failed parsing Yahoo JSON for {ticker}: {e}")))?;

    if let Some(err) = parsed.chart.error {
        return Err(QuantError::Provider {
            provider: "yahoo_finance".into(),
            message: format!("API error for {ticker}: {err}"),
        });
    }

    let result = parsed
        .chart
        .result
        .and_then(|mut v| if v.is_empty() { None } else { Some(v.remove(0)) })
        .ok_or_else(|| QuantError::Parse(format!("Yahoo JSON missing chart result for {ticker}")))?;

    let timestamps = result.timestamp.unwrap_or_default();
    let quote = result
        .indicators
        .quote
        .first()
        .ok_or_else(|| QuantError::Parse(format!("Yahoo JSON missing quote array for {ticker}")))?;

    let opens = quote.open.as_deref().unwrap_or(&[]);
    let highs = quote.high.as_deref().unwrap_or(&[]);
    let lows = quote.low.as_deref().unwrap_or(&[]);
    let closes = quote.close.as_deref().unwrap_or(&[]);
    let volumes = quote.volume.as_deref().unwrap_or(&[]);
    let adj_closes = result
        .indicators
        .adjclose
        .as_ref()
        .and_then(|v| v.first())
        .and_then(|a| a.adjclose.as_deref())
        .unwrap_or(&[]);

    let mut bars = Vec::with_capacity(timestamps.len());
    for (idx, &unix_ts) in timestamps.iter().enumerate() {
        let (Some(open), Some(high), Some(low), Some(close)) = (
            opens.get(idx).copied().flatten(),
            highs.get(idx).copied().flatten(),
            lows.get(idx).copied().flatten(),
            closes.get(idx).copied().flatten(),
        ) else {
            continue;
        };

        let adj_close = adj_closes.get(idx).copied().flatten().unwrap_or(close);
        let volume = volumes.get(idx).copied().flatten().unwrap_or(0);

        let Some(dt) = Utc.timestamp_opt(unix_ts, 0).single() else {
            continue;
        };

        bars.push(RawMarketBar {
            timestamp: normalize_trading_date(dt),
            ticker: ticker.to_string(),
            open,
            high,
            low,
            close,
            volume,
            adj_close,
            source: "yahoo_finance".to_string(),
        });
    }

    Ok(bars)
}

#[derive(Debug, Deserialize)]
struct StooqCsvRow {
    #[serde(rename = "Date")]
    date: String,
    #[serde(rename = "Open")]
    open: f64,
    #[serde(rename = "High")]
    high: f64,
    #[serde(rename = "Low")]
    low: f64,
    #[serde(rename = "Close")]
    close: f64,
    #[serde(rename = "Volume")]
    volume: Option<f64>,
}

pub fn parse_stooq_csv(ticker: &str, body: &str) -> Result<Vec<RawMarketBar>> {
    if body.trim().is_empty() || body.contains("No data") {
        return Ok(Vec::new());
    }

    let mut reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(body.as_bytes());

    let mut bars = Vec::new();
    for record in reader.deserialize::<StooqCsvRow>() {
        let row = record
            .map_err(|e| QuantError::Parse(format!("failed parsing Stooq CSV for {ticker}: {e}")))?;
        let date = NaiveDate::parse_from_str(&row.date, "%Y-%m-%d").map_err(|e| {
            QuantError::Parse(format!(
                "invalid Stooq date '{}' for {ticker}: {e}",
                row.date
            ))
        })?;
        let timestamp = date
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| QuantError::Parse("invalid midnight timestamp".into()))?
            .and_utc();

        bars.push(RawMarketBar {
            timestamp,
            ticker: ticker.to_string(),
            open: row.open,
            high: row.high,
            low: row.low,
            close: row.close,
            volume: row.volume.unwrap_or(0.0).round() as i64,
            // Stooq historical series are already split-adjusted.
            adj_close: row.close,
            source: "stooq".to_string(),
        });
    }

    Ok(bars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_yahoo_chart_json_and_normalizes_timestamp() {
        let sample = r#"{
            "chart": {
                "result": [{
                    "timestamp": [1717767000, 1718026200],
                    "indicators": {
                        "quote": [{
                            "open": [120.0, 121.5],
                            "high": [122.0, 123.0],
                            "low": [119.0, 120.5],
                            "close": [120.88, 121.79],
                            "volume": [41234567, 38901234]
                        }],
                        "adjclose": [{
                            "adjclose": [120.85, 121.76]
                        }]
                    }
                }],
                "error": null
            }
        }"#;

        let bars = parse_yahoo_chart_json("NVDA", sample).expect("yahoo parse should succeed");
        assert_eq!(bars.len(), 2);
        assert_eq!(bars[0].ticker, "NVDA");
        assert_eq!(bars[0].timestamp.to_rfc3339(), "2024-06-07T00:00:00+00:00");
        assert_eq!(bars[0].adj_close, 120.85);
        assert_eq!(bars[0].source, "yahoo_finance");
    }

    #[test]
    fn parses_stooq_csv_correctly() {
        let csv_data = "\
Date,Open,High,Low,Close,Volume
2024-06-07,120.0,122.0,119.0,120.88,41234567
2024-06-10,121.5,123.0,120.5,121.79,38901234
";
        let bars = parse_stooq_csv("NVDA", csv_data).expect("stooq parse should succeed");
        assert_eq!(bars.len(), 2);
        assert_eq!(bars[1].timestamp.to_rfc3339(), "2024-06-10T00:00:00+00:00");
        assert_eq!(bars[1].close, 121.79);
        assert_eq!(bars[1].adj_close, 121.79);
        assert_eq!(bars[1].source, "stooq");
    }
}

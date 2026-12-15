use std::env;

use crate::error::{QuantError, Result};

/// Default browser-like User-Agent to avoid blocks on free public endpoints.
pub const DEFAULT_HTTP_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub database_url: String,
    pub http_user_agent: String,
    pub fred_api_key: Option<String>,
    pub sec_edgar_user_agent: Option<String>,
    pub inter_ticker_delay_ms: u64,
    pub max_retries: u32,
    pub request_timeout_secs: u64,
}

impl AppConfig {
    /// Loads configuration from `.env` (if present) and environment variables.
    pub fn from_env() -> Result<Self> {
        let _ = dotenvy::dotenv();

        let database_url = env::var("DATABASE_URL")
            .map_err(|_| QuantError::Config("DATABASE_URL environment variable is required".into()))?;

        let http_user_agent = env::var("INGEST_HTTP_USER_AGENT")
            .unwrap_or_else(|_| DEFAULT_HTTP_USER_AGENT.to_string());

        let fred_api_key = env::var("FRED_API_KEY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty() && v != "your_fred_api_key_here");

        let sec_edgar_user_agent = env::var("SEC_EDGAR_USER_AGENT")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());

        let inter_ticker_delay_ms = env::var("INGEST_INTER_TICKER_DELAY_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(600);

        let max_retries = env::var("INGEST_MAX_RETRIES")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(3);

        let request_timeout_secs = env::var("INGEST_REQUEST_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(20);

        Ok(Self {
            database_url,
            http_user_agent,
            fred_api_key,
            sec_edgar_user_agent,
            inter_ticker_delay_ms,
            max_retries,
            request_timeout_secs,
        })
    }
}

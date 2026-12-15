use std::collections::HashMap;
use std::time::Duration;

use chrono::{Days, NaiveDate};
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, USER_AGENT};
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use serde_json::{json, Value};
use shared_types::{FundamentalEvent, QuantError, Result};
use tokio::time::sleep;
use tracing::{debug, warn};

pub const NVDA_CIK: &str = "0001045810";
pub const NVDA_TICKER: &str = "NVDA";

/// Minimum spacing between SEC EDGAR HTTP requests (200 ms => <= 5 req/s, safely under SEC 10 req/s).
const SEC_MIN_REQUEST_DELAY_MS: u64 = 200;

const REVENUE_TAGS: [&str; 3] = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
];

const EPS_TAGS: [&str; 2] = ["EarningsPerShareDiluted", "EarningsPerShareBasic"];

#[derive(Debug, Clone)]
pub struct SecEdgarClient {
    http: Client,
    max_retries: u32,
}

impl SecEdgarClient {
    pub fn new(sec_user_agent: &str, timeout_secs: u64, max_retries: u32) -> Result<Self> {
        let trimmed = sec_user_agent.trim();
        if trimmed.is_empty() {
            return Err(QuantError::Config(
                "SEC_EDGAR_USER_AGENT must be set to a non-empty contact string".into(),
            ));
        }

        let mut headers = HeaderMap::new();
        headers.insert(
            USER_AGENT,
            HeaderValue::from_str(trimmed)
                .map_err(|e| QuantError::Config(format!("invalid SEC_EDGAR_USER_AGENT: {e}")))?,
        );
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));

        let http = Client::builder()
            .default_headers(headers)
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .map_err(|e| QuantError::Config(format!("failed to build SEC HTTP client: {e}")))?;

        Ok(Self { http, max_retries })
    }

    async fn get_json_text_with_backoff(&self, url: &str) -> Result<String> {
        let mut last_error = String::new();

        for attempt in 0..=self.max_retries {
            if attempt > 0 {
                let backoff_ms = 1_000_u64.saturating_mul(1_u64 << (attempt - 1).min(5));
                warn!(
                    attempt,
                    backoff_ms,
                    %url,
                    "Retrying SEC EDGAR request with exponential backoff"
                );
                sleep(Duration::from_millis(backoff_ms)).await;
            }

            match self.http.get(url).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        return resp.text().await.map_err(|e| QuantError::Provider {
                            provider: "sec_edgar".to_string(),
                            message: format!("failed reading SEC response body: {e}"),
                        });
                    }

                    let retryable = status == StatusCode::TOO_MANY_REQUESTS
                        || status == StatusCode::REQUEST_TIMEOUT
                        || status.is_server_error();

                    last_error = format!("HTTP {status} for {url}");
                    if !retryable {
                        return Err(QuantError::Provider {
                            provider: "sec_edgar".to_string(),
                            message: last_error,
                        });
                    }
                    warn!(%status, attempt, %url, "Retryable SEC EDGAR HTTP status");
                }
                Err(err) => {
                    last_error = format!("network error: {err}");
                    warn!(error = %err, attempt, %url, "Transient SEC EDGAR HTTP error");
                }
            }
        }

        Err(QuantError::Provider {
            provider: "sec_edgar".to_string(),
            message: format!("exhausted retries ({}): {last_error}", self.max_retries),
        })
    }

    /// Fetches NVDA 10-Q and 10-K filings and XBRL facts from SEC EDGAR, returning
    /// Point-in-Time `FundamentalEvent` rows keyed strictly by `filing_date`.
    pub async fn fetch_nvda_fundamentals(
        &self,
        start_date: NaiveDate,
        end_date: NaiveDate,
    ) -> Result<Vec<FundamentalEvent>> {
        // Look back ~15 months before start_date so YoY comparisons are available at start_date.
        let fetch_start = start_date
            .checked_sub_days(Days::new(450))
            .unwrap_or(start_date);

        let submissions_url = format!("https://data.sec.gov/submissions/CIK{NVDA_CIK}.json");
        debug!(%submissions_url, "Fetching SEC EDGAR submissions for NVDA");
        let submissions_body = self.get_json_text_with_backoff(&submissions_url).await?;
        let submissions: SecSubmissionsRoot =
            serde_json::from_str(&submissions_body).map_err(|e| {
                QuantError::Parse(format!("failed parsing SEC submissions JSON: {e}"))
            })?;

        let mut filings = extract_filings_from_table(
            &submissions.filings.recent,
            fetch_start,
            end_date,
        )?;

        // Fetch older archive submission files only if they overlap [fetch_start..=end_date].
        for archive in &submissions.filings.files {
            let filing_to = NaiveDate::parse_from_str(&archive.filing_to, "%Y-%m-%d").ok();
            let filing_from = NaiveDate::parse_from_str(&archive.filing_from, "%Y-%m-%d").ok();

            let overlaps = match (filing_from, filing_to) {
                (Some(from), Some(to)) => to >= fetch_start && from <= end_date,
                _ => false,
            };
            if !overlaps {
                continue;
            }

            sleep(Duration::from_millis(SEC_MIN_REQUEST_DELAY_MS)).await;
            let archive_url = format!("https://data.sec.gov/submissions/{}", archive.name);
            debug!(%archive_url, "Fetching SEC EDGAR historical submissions archive");
            let archive_body = self.get_json_text_with_backoff(&archive_url).await?;
            let archive_table: SecFilingTable =
                serde_json::from_str(&archive_body).map_err(|e| {
                    QuantError::Parse(format!(
                        "failed parsing SEC submissions archive {}: {e}",
                        archive.name
                    ))
                })?;

            filings.extend(extract_filings_from_table(
                &archive_table,
                fetch_start,
                end_date,
            )?);
        }

        // Respect SEC rate limit before requesting CompanyFacts.
        sleep(Duration::from_millis(SEC_MIN_REQUEST_DELAY_MS)).await;
        let facts_url = format!("https://data.sec.gov/api/xbrl/companyfacts/CIK{NVDA_CIK}.json");
        debug!(%facts_url, "Fetching SEC EDGAR CompanyFacts for NVDA");
        let facts_body = self.get_json_text_with_backoff(&facts_url).await?;

        let mut events = build_fundamental_events(NVDA_TICKER, NVDA_CIK, filings, &facts_body)?;
        // Retain events from fetch_start..=end_date so downstream Pit queries have prior-year context.
        events.retain(|e| e.filing_date >= fetch_start && e.filing_date <= end_date);
        Ok(events)
    }
}

#[derive(Debug, Clone)]
pub struct SecFilingRecord {
    pub accession_number: String,
    pub form: String,
    pub filing_date: NaiveDate,
    pub report_date: Option<NaiveDate>,
    pub primary_document: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SecSubmissionsRoot {
    filings: SecFilingsContainer,
}

#[derive(Debug, Deserialize)]
struct SecFilingsContainer {
    recent: SecFilingTable,
    #[serde(default)]
    files: Vec<SecArchiveRef>,
}

#[derive(Debug, Deserialize)]
struct SecArchiveRef {
    name: String,
    #[serde(rename = "filingFrom")]
    filing_from: String,
    #[serde(rename = "filingTo")]
    filing_to: String,
}

#[derive(Debug, Deserialize)]
struct SecFilingTable {
    #[serde(rename = "accessionNumber", default)]
    accession_number: Vec<String>,
    #[serde(rename = "filingDate", default)]
    filing_date: Vec<String>,
    #[serde(rename = "reportDate", default)]
    report_date: Vec<String>,
    #[serde(default)]
    form: Vec<String>,
    #[serde(rename = "primaryDocument", default)]
    primary_document: Vec<String>,
}

fn extract_filings_from_table(
    table: &SecFilingTable,
    start_date: NaiveDate,
    end_date: NaiveDate,
) -> Result<Vec<SecFilingRecord>> {
    let mut out = Vec::new();
    let len = table
        .accession_number
        .len()
        .min(table.filing_date.len())
        .min(table.form.len());

    for i in 0..len {
        let form = table.form[i].trim();
        if form != "10-Q" && form != "10-K" {
            continue;
        }

        let filing_date =
            NaiveDate::parse_from_str(table.filing_date[i].trim(), "%Y-%m-%d").map_err(|e| {
                QuantError::Parse(format!(
                    "invalid SEC filingDate '{}': {e}",
                    table.filing_date[i]
                ))
            })?;

        if filing_date < start_date || filing_date > end_date {
            continue;
        }

        let report_date = table
            .report_date
            .get(i)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok());

        let primary_document = table
            .primary_document
            .get(i)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        out.push(SecFilingRecord {
            accession_number: table.accession_number[i].trim().to_string(),
            form: form.to_string(),
            filing_date,
            report_date,
            primary_document,
        });
    }

    Ok(out)
}

#[derive(Debug, Clone)]
struct XbrlFactItem {
    tag: String,
    start: NaiveDate,
    end: NaiveDate,
    val: f64,
    accn: String,
    fy: Option<i32>,
    fp: Option<String>,
    filed: NaiveDate,
}

impl XbrlFactItem {
    fn duration_days(&self) -> i64 {
        (self.end - self.start).num_days()
    }
}

fn extract_xbrl_facts(
    us_gaap: &serde_json::Map<String, Value>,
    tags: &[&str],
    unit_key: &str,
) -> Vec<XbrlFactItem> {
    let mut facts = Vec::new();

    for &tag in tags {
        let Some(entries) = us_gaap
            .get(tag)
            .and_then(|t| t.get("units"))
            .and_then(|u| u.get(unit_key))
            .and_then(|v| v.as_array())
        else {
            continue;
        };

        for item in entries {
            let Some(accn) = item.get("accn").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(filed_str) = item.get("filed").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(start_str) = item.get("start").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(end_str) = item.get("end").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(val) = item.get("val").and_then(|v| v.as_f64()) else {
                continue;
            };
            if !val.is_finite() {
                continue;
            }

            let (Ok(filed), Ok(start), Ok(end)) = (
                NaiveDate::parse_from_str(filed_str, "%Y-%m-%d"),
                NaiveDate::parse_from_str(start_str, "%Y-%m-%d"),
                NaiveDate::parse_from_str(end_str, "%Y-%m-%d"),
            ) else {
                continue;
            };

            let fy = item
                .get("fy")
                .and_then(|v| v.as_i64())
                .and_then(|v| i32::try_from(v).ok());
            let fp = item
                .get("fp")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            facts.push(XbrlFactItem {
                tag: tag.to_string(),
                start,
                end,
                val,
                accn: accn.to_string(),
                fy,
                fp,
                filed,
            });
        }
    }

    facts
}

fn duration_matches_form(form: &str, days: i64) -> bool {
    match form {
        "10-Q" => (75..=105).contains(&days),
        "10-K" => (340..=385).contains(&days),
        _ => false,
    }
}

fn tag_priority(tag: &str, ordered_tags: &[&str]) -> usize {
    ordered_tags
        .iter()
        .position(|&t| t == tag)
        .unwrap_or(ordered_tags.len())
}

fn select_current_and_prior_fact<'a>(
    candidates: &[&'a XbrlFactItem],
    form: &str,
    report_date: Option<NaiveDate>,
    ordered_tags: &[&str],
) -> (Option<&'a XbrlFactItem>, Option<&'a XbrlFactItem>) {
    let matching: Vec<&XbrlFactItem> = candidates
        .iter()
        .copied()
        .filter(|f| duration_matches_form(form, f.duration_days()))
        .collect();

    if matching.is_empty() {
        return (None, None);
    }

    let current = if let Some(rep_date) = report_date {
        matching
            .iter()
            .copied()
            .filter(|f| (f.end - rep_date).num_days().abs() <= 15)
            .min_by_key(|f| {
                (
                    tag_priority(&f.tag, ordered_tags),
                    (f.end - rep_date).num_days().abs(),
                )
            })
            .or_else(|| {
                matching
                    .iter()
                    .copied()
                    .max_by_key(|f| (f.end, std::cmp::Reverse(tag_priority(&f.tag, ordered_tags))))
            })
    } else {
        matching
            .iter()
            .copied()
            .max_by_key(|f| (f.end, std::cmp::Reverse(tag_priority(&f.tag, ordered_tags))))
    };

    let prior = current.and_then(|curr| {
        matching
            .iter()
            .copied()
            .filter(|f| {
                let diff = (curr.end - f.end).num_days();
                (340..=390).contains(&diff)
            })
            .min_by_key(|f| {
                (
                    tag_priority(&f.tag, ordered_tags),
                    ((curr.end - f.end).num_days() - 365).abs(),
                )
            })
    });

    (current, prior)
}

/// Joins SEC EDGAR submission records with CompanyFacts JSON into Point-in-Time
/// `FundamentalEvent` structs sorted chronologically by `filing_date`.
pub fn build_fundamental_events(
    ticker: &str,
    cik: &str,
    mut filings: Vec<SecFilingRecord>,
    company_facts_json: &str,
) -> Result<Vec<FundamentalEvent>> {
    // Deduplicate filings by accession_number and sort chronologically by filing_date.
    let mut by_accn: HashMap<String, SecFilingRecord> = HashMap::new();
    for f in filings.drain(..) {
        by_accn.entry(f.accession_number.clone()).or_insert(f);
    }
    let mut unique_filings: Vec<SecFilingRecord> = by_accn.into_values().collect();
    unique_filings.sort_by_key(|f| (f.filing_date, f.accession_number.clone()));

    let root: Value = serde_json::from_str(company_facts_json)
        .map_err(|e| QuantError::Parse(format!("failed parsing SEC CompanyFacts JSON: {e}")))?;

    let us_gaap = root
        .get("facts")
        .and_then(|f| f.get("us-gaap"))
        .and_then(|g| g.as_object())
        .ok_or_else(|| QuantError::Parse("SEC CompanyFacts missing facts.us-gaap".into()))?;

    let rev_facts = extract_xbrl_facts(us_gaap, &REVENUE_TAGS, "USD");
    let eps_facts = extract_xbrl_facts(us_gaap, &EPS_TAGS, "USD/shares");

    let mut rev_by_accn: HashMap<&str, Vec<&XbrlFactItem>> = HashMap::new();
    for fact in &rev_facts {
        rev_by_accn.entry(fact.accn.as_str()).or_default().push(fact);
    }
    let mut eps_by_accn: HashMap<&str, Vec<&XbrlFactItem>> = HashMap::new();
    for fact in &eps_facts {
        eps_by_accn.entry(fact.accn.as_str()).or_default().push(fact);
    }

    let mut events: Vec<FundamentalEvent> = Vec::with_capacity(unique_filings.len());

    for filing in unique_filings {
        // Strict Point-in-Time filter: only facts belonging to this accession and filed <= filing_date.
        let rev_candidates: Vec<&XbrlFactItem> = rev_by_accn
            .get(filing.accession_number.as_str())
            .map(|v| {
                v.iter()
                    .copied()
                    .filter(|f| f.filed <= filing.filing_date)
                    .collect()
            })
            .unwrap_or_default();

        let eps_candidates: Vec<&XbrlFactItem> = eps_by_accn
            .get(filing.accession_number.as_str())
            .map(|v| {
                v.iter()
                    .copied()
                    .filter(|f| f.filed <= filing.filing_date)
                    .collect()
            })
            .unwrap_or_default();

        let (curr_rev, prior_rev_same_filing) = select_current_and_prior_fact(
            &rev_candidates,
            &filing.form,
            filing.report_date,
            &REVENUE_TAGS,
        );
        let (curr_eps, prior_eps_same_filing) = select_current_and_prior_fact(
            &eps_candidates,
            &filing.form,
            filing.report_date,
            &EPS_TAGS,
        );

        let period_end_date = filing
            .report_date
            .or_else(|| curr_rev.map(|f| f.end))
            .or_else(|| curr_eps.map(|f| f.end));

        let fiscal_period = curr_rev
            .or(curr_eps)
            .and_then(|f| match (f.fy, f.fp.as_deref()) {
                (Some(fy), Some(fp)) => Some(format!("FY{fy}{fp}")),
                _ => None,
            })
            .unwrap_or_else(|| {
                format!(
                    "{}_{}",
                    filing.form,
                    period_end_date.unwrap_or(filing.filing_date)
                )
            });

        // Compute YoY revenue growth strictly Point-in-Time:
        // 1) Prefer comparative prior-year fact disclosed inside this same filing.
        // 2) Fallback to an earlier filing (filing_date < current.filing_date) of the same form
        //    whose period_end_date is ~1 year prior.
        let prior_rev_val = prior_rev_same_filing.map(|f| f.val).or_else(|| {
            let curr_end = period_end_date?;
            events
                .iter()
                .rev()
                .find(|prev| {
                    prev.event_type == filing.form
                        && prev.filing_date < filing.filing_date
                        && prev
                            .period_end_date
                            .map(|pe| (340..=390).contains(&(curr_end - pe).num_days()))
                            .unwrap_or(false)
                })
                .and_then(|prev| prev.revenue)
        });

        let revenue = curr_rev.map(|f| f.val);
        let yoy_rev_growth = match (revenue, prior_rev_val) {
            (Some(curr), Some(prev)) if prev > 0.0 => Some((curr - prev) / prev),
            _ => None,
        };

        let raw_payload = json!({
            "cik": cik,
            "accession_number": filing.accession_number,
            "form": filing.form,
            "filing_date": filing.filing_date.to_string(),
            "report_date": period_end_date.map(|d| d.to_string()),
            "primary_document": filing.primary_document,
            "revenue_fact": curr_rev.map(|f| json!({
                "tag": f.tag,
                "start": f.start.to_string(),
                "end": f.end.to_string(),
                "val": f.val,
                "fy": f.fy,
                "fp": f.fp,
            })),
            "prior_year_revenue": prior_rev_val,
            "eps_fact": curr_eps.map(|f| json!({
                "tag": f.tag,
                "start": f.start.to_string(),
                "end": f.end.to_string(),
                "val": f.val,
                "fy": f.fy,
                "fp": f.fp,
            })),
            "prior_year_eps": prior_eps_same_filing.map(|f| f.val),
        });

        events.push(FundamentalEvent {
            ticker: ticker.to_string(),
            event_type: filing.form,
            fiscal_period,
            period_end_date,
            filing_date: filing.filing_date,
            eps_actual: curr_eps.map(|f| f.val),
            eps_estimate: None,
            eps_surprise_pct: None,
            revenue,
            yoy_rev_growth,
            source: "sec_edgar".to_string(),
            raw_payload,
        });
    }

    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_point_in_time_nvda_10q_event_without_mixing_ytd_facts() {
        let filings = vec![SecFilingRecord {
            accession_number: "0001045810-24-000264".to_string(),
            form: "10-Q".to_string(),
            filing_date: NaiveDate::from_ymd_opt(2024, 8, 28).unwrap(),
            report_date: Some(NaiveDate::from_ymd_opt(2024, 7, 28).unwrap()),
            primary_document: Some("nvda-20240728.htm".to_string()),
        }];

        // Includes:
        // - Current 3M quarter (91 days): 30,040,000,000
        // - Prior-year 3M quarter (91 days): 13,507,000,000
        // - 6M YTD figure (182 days): 56,084,000,000 (must be ignored for 10-Q standalone!)
        let company_facts = r#"{
            "facts": {
                "us-gaap": {
                    "RevenueFromContractWithCustomerExcludingAssessedTax": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2024-04-29",
                                    "end": "2024-07-28",
                                    "val": 30040000000.0,
                                    "accn": "0001045810-24-000264",
                                    "fy": 2025,
                                    "fp": "Q2",
                                    "form": "10-Q",
                                    "filed": "2024-08-28"
                                },
                                {
                                    "start": "2023-05-01",
                                    "end": "2023-07-30",
                                    "val": 13507000000.0,
                                    "accn": "0001045810-24-000264",
                                    "fy": 2025,
                                    "fp": "Q2",
                                    "form": "10-Q",
                                    "filed": "2024-08-28"
                                },
                                {
                                    "start": "2024-01-29",
                                    "end": "2024-07-28",
                                    "val": 56084000000.0,
                                    "accn": "0001045810-24-000264",
                                    "fy": 2025,
                                    "fp": "Q2",
                                    "form": "10-Q",
                                    "filed": "2024-08-28"
                                }
                            ]
                        }
                    },
                    "EarningsPerShareDiluted": {
                        "units": {
                            "USD/shares": [
                                {
                                    "start": "2024-04-29",
                                    "end": "2024-07-28",
                                    "val": 0.67,
                                    "accn": "0001045810-24-000264",
                                    "fy": 2025,
                                    "fp": "Q2",
                                    "form": "10-Q",
                                    "filed": "2024-08-28"
                                }
                            ]
                        }
                    }
                }
            }
        }"#;

        let events = build_fundamental_events("NVDA", NVDA_CIK, filings, company_facts)
            .expect("SEC build should succeed");
        assert_eq!(events.len(), 1);
        let ev = &events[0];
        assert_eq!(ev.ticker, "NVDA");
        assert_eq!(ev.event_type, "10-Q");
        assert_eq!(ev.fiscal_period, "FY2025Q2");
        assert_eq!(ev.filing_date, NaiveDate::from_ymd_opt(2024, 8, 28).unwrap());
        assert_eq!(ev.revenue, Some(30_040_000_000.0));
        assert_eq!(ev.eps_actual, Some(0.67));
        let expected_yoy = (30_040_000_000.0 - 13_507_000_000.0) / 13_507_000_000.0;
        assert!((ev.yoy_rev_growth.unwrap() - expected_yoy).abs() < 1e-9);
        assert_eq!(ev.raw_payload["accession_number"], "0001045810-24-000264");
    }
}

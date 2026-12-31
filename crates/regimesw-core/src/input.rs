//! Named numeric columns in file order. Missing rows never join unrelated lags.
use crate::Result;
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Copy)]
pub enum Missing {
    Reject,
    Longest,
}
#[derive(Debug)]
pub struct Sample {
    pub values: Vec<f64>,
    pub columns: usize,
    /// Zero-based start in the original records, excluding any header.
    pub start: usize,
    pub records: usize,
}
fn number(s: &str) -> Result<f64> {
    let s = s.trim();
    if ["", "NA", "N/A", "NaN", "null", "."]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(f64::NAN);
    }
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or("invalid numeric field")
}
pub fn read(path: impl AsRef<Path>, names: &[&str], missing: Missing) -> Result<Sample> {
    let path = path.as_ref();
    let mut data = Vec::new();
    let p = names.len().max(1);
    if names
        .iter()
        .enumerate()
        .any(|(i, s)| s.is_empty() || names[..i].contains(s))
    {
        return Err("empty or repeated column");
    }
    match path.extension().and_then(|s| s.to_str()) {
        Some("csv") => {
            if names.is_empty() {
                return Err("select CSV fields with --columns NAME[,NAME...]");
            }
            let mut csv = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_path(path)
                .map_err(|_| "cannot open CSV")?;
            let header = csv.headers().map_err(|_| "invalid header")?;
            let ids = names
                .iter()
                .map(|name| {
                    let mut matches = header.iter().enumerate().filter(|(_, s)| s == name);
                    let (i, _) = matches.next().ok_or("unknown CSV column")?;
                    if matches.next().is_some() {
                        return Err("ambiguous CSV header");
                    }
                    Ok(i)
                })
                .collect::<Result<Vec<_>>>()?;
            let mut row = csv::StringRecord::new();
            while csv.read_record(&mut row).map_err(|_| "invalid CSV row")? {
                for &i in &ids {
                    data.push(number(&row[i])?)
                }
            }
        }
        Some("json") => {
            let file = std::fs::File::open(path).map_err(|_| "cannot open JSON")?;
            let rows: Vec<Value> = serde_json::from_reader(std::io::BufReader::new(file))
                .map_err(|_| "expected JSON array")?;
            let parse = |v: &Value| match v {
                Value::Null => Ok(f64::NAN),
                Value::String(s) => number(s),
                _ => v.as_f64().ok_or("expected JSON numeric field"),
            };
            for row in rows {
                if names.is_empty() {
                    data.push(parse(&row)?)
                } else {
                    let obj = row.as_object().ok_or("expected JSON records")?;
                    for &name in names {
                        data.push(parse(obj.get(name).unwrap_or(&Value::Null))?)
                    }
                }
            }
        }
        _ => {
            if !names.is_empty() {
                return Err("named columns require .csv or .json");
            }
            for s in std::fs::read_to_string(path)
                .map_err(|_| "cannot read series")?
                .split_whitespace()
            {
                data.push(number(s)?)
            }
        }
    }
    let records = data.len() / p;
    let (mut start, mut best, mut len) = (0, 0, 0);
    for (i, row) in data.chunks_exact(p).enumerate() {
        if row.iter().all(|v| v.is_finite()) {
            len += 1;
            if len > best {
                best = len;
                start = i + 1 - len
            }
        } else if matches!(missing, Missing::Reject) {
            return Err("missing data (use --longest for longest complete interval)");
        } else {
            len = 0
        }
    }
    if best == 0 {
        return Err("no complete observations");
    }
    data.copy_within(start * p..(start + best) * p, 0);
    data.truncate(best * p);
    Ok(Sample {
        values: data,
        columns: p,
        start,
        records,
    })
}

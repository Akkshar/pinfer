//! UTC timestamps without a date crate.
//!
//! The Pi's clock is about 27 h behind (no NTP on the wire), so records carry
//! the Pi's time *and* a laptop-UTC estimate (Pi time + an offset the laptop
//! passes in at launch).

use std::time::{SystemTime, UNIX_EPOCH};

/// Milliseconds since the Unix epoch on this machine's clock.
pub fn now_unix_ms() -> i64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_millis() as i64,
        Err(e) => -(e.duration().as_millis() as i64),
    }
}

/// Days since 1970-01-01 to a civil (year, month, day), proleptic Gregorian.
/// Howard Hinnant's algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `2026-12-19T17:36:57.123+00:00` for a Unix time in milliseconds.
pub fn iso_utc_ms(unix_ms: i64) -> String {
    let secs = unix_ms.div_euclid(1000);
    let ms = unix_ms.rem_euclid(1000);
    let (y, mo, d) = civil_from_days(secs.div_euclid(86_400));
    let sod = secs.rem_euclid(86_400);
    format!(
        "{y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}.{ms:03}+00:00",
        sod / 3600,
        (sod / 60) % 60,
        sod % 60
    )
}

/// The Pi's current time as ISO 8601 UTC.
pub fn now_iso() -> String {
    iso_utc_ms(now_unix_ms())
}

/// A compact UTC stamp for ids and file names: `20261219T173657Z`.
pub fn compact_utc(unix_ms: i64) -> String {
    let s = iso_utc_ms(unix_ms);
    format!(
        "{}{}{}T{}{}{}Z",
        &s[0..4],
        &s[5..7],
        &s[8..10],
        &s[11..13],
        &s[14..16],
        &s[17..19]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_instants() {
        assert_eq!(iso_utc_ms(0), "1970-01-01T00:00:00.000+00:00");
        // 2026-12-19T17:36:57Z = 1797701817 s.
        assert_eq!(
            iso_utc_ms(1_797_701_817_123),
            "2026-12-19T17:36:57.123+00:00"
        );
        assert_eq!(iso_utc_ms(951_782_400_000), "2000-02-29T00:00:00.000+00:00");
        assert_eq!(compact_utc(1_797_701_817_123), "20261219T173657Z");
        assert_eq!(iso_utc_ms(-1), "1969-12-31T23:59:59.999+00:00");
    }
}

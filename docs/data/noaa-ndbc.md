# Source: NOAA NDBC buoys

**What:** wind speed/dir, wave height, water temp, barometric pressure.
**Cadence:** 10–60 min depending on station. **License:** US Gov public domain.

## Schema (raw zone)
`(station_id, obs_time_utc, wdir, wspd, wvht, pres, wtmp, ...)` — stored
exactly as returned, immutable, partitioned by station/date.

## Quirks (learned the hard way — keep this list growing)
- Stations go dark for days-to-weeks (maintenance, storms). **Never
  forward-fill silently**: `minutes_since_last_report` is a model feature
  so dead sensors widen predicted uncertainty (design goal G4).
- Sensor drift before failure: pressure drifting >5mb vs. nearest-neighbor
  consensus triggers a quality flag (pipeline/quality/).
- Historical vs. real-time endpoints disagree on column formats. The
  connector normalizes; raw zone preserves both verbatim.
- Some stations report in non-obvious local conventions pre-2010 — we only
  ingest 2015+.

## Outage runbook
docs/runbooks/upstream-outage.md — degrade to wider bands, never to
missing forecasts.

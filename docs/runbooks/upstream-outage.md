# Runbook: upstream source outage (NDBC / CO-OPS / USGS)

**Principle: degrade to wider uncertainty, never to missing forecasts.**

1. Quality dashboard shows staleness per source. Confirm scope: one
   station vs. regional vs. API-wide.
2. Nothing to do for the model — `minutes_since_last_report` features
   already widen bands automatically. Verify bands visibly widened on
   affected tiles (spot-check 3).
3. API-wide outage >24h: banner on affected regions ("running on reduced
   sensor data — confidence lowered"), pin status page link.
4. Schema change (it happens mid-season): connector fails closed → raw
   zone keeps last-good; fix connector against archived raw payloads;
   backfill; note in CHANGELOG.
5. Postmortem if user-visible >6h. Publish it — "surviving NOAA's API
   migration" is content.

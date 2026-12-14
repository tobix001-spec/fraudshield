# Load testing (Locust)

`locustfile.py` pre-generates realistic transactions with the synthetic generator and sends:

| Task | Weight | Locust name |
|---|---|---|
| `POST /predict` (1 txn) | 10 | `POST /predict` |
| `POST /predict/batch` (50 txns) | 1 | `POST /predict/batch [50]` |

Every request uses a fresh `transaction_id` and the current UTC timestamp.

## Run

1. Start the API, e.g. `docker compose up -d api redis` (or `uvicorn` locally).
2. Headless run, 100 concurrent users, ramp up 20/s, 2 minutes:

```bash
mkdir -p reports
locust -f loadtest/locustfile.py --headless -u 100 -r 20 -t 2m \
    --host http://localhost:8000 --csv reports/loadtest
```

PowerShell (one line):

```powershell
.venv\Scripts\locust.exe -f loadtest/locustfile.py --headless -u 100 -r 20 -t 2m --host http://localhost:8000 --csv reports/loadtest
```

Interactive UI: drop `--headless ... --csv ...` and open http://localhost:8089.

## Reading the results

- `reports/loadtest_stats.csv`: per-endpoint `Requests/s`, `50%` (p50), `99%` (p99), failures.
  Use the `POST /predict` row for the resume SLO (**p99 < 50 ms**) and the `Aggregated` row for
  total throughput.
- `reports/loadtest_stats_history.csv`: time series, useful for plots.
- Locust latency is client-side (includes HTTP and network). Server-side latency is in
  Prometheus: `histogram_quantile(0.99, rate(fraudshield_prediction_latency_seconds_bucket[1m]))`.

Tips: the load generator competes for CPU with the API when both run on one machine. For
cleaner numbers use `--processes -1` (Locust >= 2.19) or run Locust on another host.

## Knobs (env vars)

| Var | Default | Meaning |
|---|---|---|
| `LOADTEST_N_USERS` | 500 | synthetic users to sample profiles from |
| `LOADTEST_DAYS` | 3 | days of synthetic history generated |
| `LOADTEST_BATCH_SIZE` | 50 | transactions per batch request |
| `LOADTEST_BATCH_FORMAT` | `object` | `object` = `{"transactions": [...]}`, `list` = bare list (auto-fallback on 422) |

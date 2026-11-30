# Bull or Bear

> Will the price go up or down in the next candle?

Bull or Bear predicts whether a crypto price will close higher (**Bull**) or lower (**Bear**) at the
end of the next candle, across several time frames.

> **Not financial advice.** Predictions can be wrong. Use them for learning and research, not for
> trading decisions.

## How to run

> **Requires** [Docker](https://www.docker.com/). On Windows, run the scripts from WSL or Git Bash.

```bash
# Start the app at http://localhost:5180 (live reload)
./scripts/start.sh

# Stop
./scripts/stop.sh
```

## Folder structure

```text
bull-or-bear/
├── training/                  Python: data download, training, testing and model export
│   ├── download.py            Binance candle archive → data/btcusdt_<interval>.parquet
│   ├── train.py               features, model, release gate, JSON export, parity fixtures
│   ├── test_download.py       candle data validation tests
│   ├── test_train.py          release gate regression tests
│   └── Dockerfile
│
├── web/                       React + TypeScript + Vite single-page app
│   ├── public/
│   │   └── models/            exported models, one JSON file per time frame
│   ├── src/
│   │   ├── App.tsx            page layout: ticker, signal, scoreboard, chart, past calls
│   │   ├── predict.ts         features and tree evaluation, mirroring train.py
│   │   ├── explain.ts         turns a call into its top reasons
│   │   ├── binance.ts         live candles from Binance
│   │   ├── Chart.tsx          candlestick chart, live price, call markers, tooltips
│   │   └── predict.test.ts    parity tests against training/train.py
│   └── Dockerfile
│
├── scripts/
│   ├── start.sh / stop.sh     start or stop the app at http://localhost:5180
│   ├── test.sh                training tests, type check and browser/training parity tests
│   ├── build.sh               production build into web/dist
│   ├── preview.sh             serve the production build at http://localhost:4173
│   ├── train.sh               download candles, retrain, gate and export (./scripts/train.sh 30m 4h)
│   └── release.sh             test, build and fast-forward master (the live site) to development
│
├── data/                      gitignored: downloaded candles
├── .github/workflows/         nightly retraining
└── docker-compose.yml
```

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for:

- how to propose a change
- the checks to run before opening a pull request
- the rules any model change has to follow
- the contribution terms

## License

Bull or Bear is **source-available** under the [PolyForm Noncommercial License 1.0.0](LICENSE).

- ✅ **Allowed:** use, copy, modify and share it for any noncommercial purpose: personal use, hobby
  projects, research, education, charities and government use.
- ❌ **Not permitted:** commercial use of any kind, whether you run it on its own, bundle it into a
  product, or offer it as a hosted or networked service.
- It comes as is, without any warranty. Nothing it shows is financial advice.

**Third-party components keep their own licenses**, including
[TradingView Lightweight Charts](https://github.com/tradingview/lightweight-charts) (Apache 2.0, which
asks for the TradingView logo shown on the chart), the Anton, Inter and JetBrains Mono fonts (SIL Open
Font License) and the Bitcoin logo (public domain). Market data comes from Binance and is subject to
[Binance's terms](https://www.binance.com/en/terms).

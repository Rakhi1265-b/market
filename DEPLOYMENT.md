# Run on the web

The Docker image runs Flask with Gunicorn on port 7860. It installs the CPU version of PyTorch. Keep one worker: background training jobs are stored in that worker's memory. Four HTTP threads keep job polling responsive during training.

## Hugging Face Spaces (Docker)

Create a public Docker Space with a blank template. Copy this repository's application files and Dockerfile into the Space repository. At the top of its README, use:

```yaml
---
title: Crypto Robo Advisor
emoji: 📈
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
---
```

The Space builds the Dockerfile automatically and provides a public app URL. Set `SECRET_KEY` as a Space secret for stable sessions across restarts. Without it, each startup generates a random key and resets sessions. Jobs and results are ephemeral and disappear when the app restarts or sleeps.

## Other Docker hosts

Build this Dockerfile, route HTTPS to port 7860 (or set PORT), and set a random SECRET_KEY. Provision enough memory for PyTorch, pandas, and seven-model training; small 512 MB instances may exhaust memory. Use /health for health checks. Keep a single instance until a shared job store is added.

Only upload datasets you are comfortable sending to the chosen hosting service. The app processes uploads in memory. The bundled sample is synthetic.

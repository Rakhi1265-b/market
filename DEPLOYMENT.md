# Run on the web

The Docker image runs Flask with Gunicorn on port 7860. It installs the CPU version of PyTorch. Keep one worker: background training jobs are stored in that worker's memory. Four HTTP threads keep job polling responsive during training.

## Render

Open https://render.com/deploy?repo=https://github.com/Rakhi1265-b/market and sign in. The included render.yaml creates a free Docker web service, generates a session secret and configures the health endpoint. Review the plan before deploying; this repository does not request a paid plan. Free instances may sleep and have limited memory, so start with the 500-row synthetic sample. If seven-model training exhausts the host's memory, a larger instance will require a separate paid-plan decision.

## Hugging Face Spaces (Docker, alternative)

Docker Spaces currently require an eligible paid Hugging Face plan. No subscription is included or requested by this project.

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

# Diarization

A small web service for uploading audio and returning a speaker-labeled transcript.

## Local run

```bash
python3 -m venv work/.venv
source work/.venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="your_key"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000.

## Deploy on Render

1. Push this folder to GitHub, GitLab, or Bitbucket.
2. In Render, create a new Blueprint from the repo.
3. Set `OPENAI_API_KEY` when Render asks for environment variables.

The included `render.yaml` creates one Docker web service with `/healthz` as the health check.

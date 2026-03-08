# Deploy SimLab to Hugging Face Spaces

Use this to get a **Hugging Face Spaces link** (e.g. `https://YOUR_USERNAME-simlab-env.hf.space`).

## Option 1: Docker Space (OpenEnv API only)

1. Go to [https://huggingface.co/spaces](https://huggingface.co/spaces) and click **Create new Space**.
2. Choose:
   - **Name:** e.g. `simlab-env`
   - **SDK:** **Docker**
   - **Visibility:** Public (or Private)
3. Push this repo (or the contents) to the Space repo, or copy the `Dockerfile` from the repo root into the Space.
4. In the Space repo, the **Dockerfile** must be at the root. If your Space is a clone of simlab, the root already has the Dockerfile. If you created an empty Space, add a Dockerfile with:

   ```dockerfile
   FROM python:3.11-slim
   WORKDIR /app
   RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
   COPY pyproject.toml ./
   COPY lab_env ./lab_env/
   RUN pip install --no-cache-dir -e .
   ENV PORT=7860
   EXPOSE 7860
   CMD uvicorn lab_env.openenv_adapter:app --host 0.0.0.0 --port ${PORT}
   ```

5. Build and run. Your Space link will be:
   - **`https://huggingface.co/spaces/YOUR_USERNAME/simlab-env`**
   - or **`https://YOUR_USERNAME-simlab-env.hf.space`**

That Space serves the **OpenEnv API** (POST /reset, POST /step, GET /state, GET /metadata). It does **not** serve the full Next.js Training/Workflow UI; for that you run the app locally or host it elsewhere.

## Option 2: Link to an existing Space

If the OpenEnv org or someone else has already deployed SimLab, the link might be:

- **OpenEnv org:** [https://huggingface.co/openenv](https://huggingface.co/openenv) (list of envs; SimLab may be listed there if published)

Once your Space is live, use **`https://huggingface.co/spaces/YOUR_USERNAME/simlab-env`** as the Hugging Face Spaces link.

---

## Troubleshooting

### "Initialization step 'init' failed" / "Could not resolve host: huggingface.co"

This error comes from **Hugging Face’s own runtime**, not from this repo’s Dockerfile. Their init step runs a `curl` to `huggingface.co` inside the container; when DNS fails, the Space gets stuck at "Starting".

**What to try:**

1. **Retry**  
   Restart the Space or trigger a rebuild (e.g. push an empty commit). The failure is often transient.

2. **Change hardware**  
   In the Space **Settings → Space hardware**, try a different option (e.g. CPU vs a GPU). Some backends have different network/DNS behavior.

3. **Wait and retry later**  
   If Hugging Face is having DNS or network issues, check [Hugging Face Status](https://status.huggingface.co) and try again later.

4. **Confirm Space config**  
   Ensure the Space README YAML includes `sdk: docker` and `app_port: 7860` so the runner uses the correct port.

If it still fails after retries, it’s likely a platform limitation; consider opening a topic on [Hugging Face Spaces forums](https://discuss.huggingface.co/c/spaces/10) with your Space link and the full error log.

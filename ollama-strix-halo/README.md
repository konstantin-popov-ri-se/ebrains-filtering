# Ollama on Ryzen AI MAX+ 395 / Radeon 8060S

Run Ollama in Docker on Ubuntu 26.04, expose its HTTP API to the host, and use AMD ROCm to accelerate inference on the integrated **Radeon 8060S** GPU.

## Design

The Compose service uses the official `ollama/ollama:rocm` image and passes through:

- `/dev/kfd` — AMD Kernel Fusion Driver interface used for GPU compute.
- `/dev/dri` — DRM render devices used by the graphics/compute stack.

The image contains Ollama and its ROCm user-space libraries. The host must still provide a working **amdgpu kernel driver and firmware**; Docker cannot supply those host components. No host ROCm toolkit installation is required.

The API listens on `0.0.0.0` inside the container so Docker forwarding works, but Compose publishes it only to **`127.0.0.1:11434`** on the host. Model files are stored in the `ollama-models` named volume.

### Why ROCm rather than the NPU?

The Ryzen AI MAX+ 395 also contains a Ryzen AI/XDNA NPU, but this Ollama service does **not** use it. Ollama's relevant acceleration path for this project is ROCm on the Radeon 8060S (Strix Halo, `gfx1151`). CPU execution remains the fallback if GPU discovery or offload fails. Do not interpret successful inference alone as proof of GPU acceleration; verify placement with `ollama ps`.

## 1. Prepare Ubuntu

Use an Ubuntu 26.04 kernel and linux-firmware release with working Strix Halo support. Update the host before troubleshooting containers:

```bash
sudo apt update
sudo apt full-upgrade
sudo reboot
```

Install Docker Engine, the Compose v2 plugin, and curl. One Ubuntu-package route is:

```bash
sudo apt install docker.io docker-compose-v2 curl make
sudo systemctl enable --now docker
sudo usermod -aG docker,render,video "$USER"
```

Log out and back in after changing groups, then confirm:

```bash
docker info
docker compose version
ls -l /dev/kfd /dev/dri/renderD*
```

Docker's official Engine repository is another option when a newer supported Engine is preferred. Rootful Docker is the simplest device-passthrough configuration. Rootless Docker can require additional device and cgroup permissions.

## 2. Start Ollama

```bash
cd /ollama-strix-halo
cp .env.example .env
make up
```

`make up` checks the host, pulls the current ROCm image, and starts the service. To perform those steps individually:

```bash
./scripts/check-host.sh
docker compose pull
docker compose up -d
docker compose ps
```

Watch startup and GPU discovery:

```bash
docker compose logs -f ollama
```

The host API should now answer:

```bash
curl http://127.0.0.1:11434/api/tags
```

## 3. Download and run a model

Start with an 8B quantized model to validate the installation:

```bash
make pull MODEL=llama3.1:8b
make test MODEL=llama3.1:8b
```

Or use the native CLI directly:

```bash
docker compose exec ollama ollama run llama3.1:8b
```

The smoke test performs a short generation and then runs `ollama ps`. For full model offload, its `PROCESSOR` column should show **`100% GPU`**. A CPU/GPU split means not all layers were offloaded; a CPU-only result requires troubleshooting.

Example host inference request:

```bash
curl http://127.0.0.1:11434/api/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "llama3.1:8b",
    "prompt": "Explain ROCm in one paragraph.",
    "stream": false
  }'
```

Ollama also exposes an OpenAI-compatible endpoint at:

```text
http://127.0.0.1:11434/v1
```

For example, set an OpenAI SDK's `base_url` to that address and use a dummy API key if the client requires one. The local Ollama API itself is unauthenticated.

## Performance and memory configuration

The default `.env.example` starts conservatively:

```dotenv
OLLAMA_KEEP_ALIVE=30m
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_NUM_PARALLEL=1
```

This avoids loading multiple models or duplicating large contexts before baseline memory behavior is known. The Radeon 8060S uses platform memory rather than a conventional discrete GPU's dedicated VRAM, so the model, KV cache, desktop, and other applications share memory resources.

For best results:

1. **Verify GPU offload first.** Never tune concurrency to compensate for accidental CPU inference.
2. **Use quantized GGUF models distributed by Ollama.** Quantization reduces memory bandwidth pressure and allows larger models.
3. **Keep a model loaded.** `OLLAMA_KEEP_ALIVE=30m` avoids repeated model-load latency; use `-1` to keep it loaded indefinitely if memory policy permits. Clients can override it per request: `spam-filter-agent` sends its own `OLLAMA_KEEP_ALIVE` (e.g. `-1`) and loads its model at startup, so mail arriving after a quiet period doesn't wait for a model load.
   Clients should also agree on the context size (`num_ctx`): a request with a different context size than the loaded model's makes Ollama reload the model. `spam-filter-agent` uses 8192 tokens by default (`OLLAMA_NUM_CTX`).
4. **Increase context gradually.** KV-cache memory grows with context length and parallelism.
5. **Increase `OLLAMA_NUM_PARALLEL` only after measurement.** It can improve aggregate throughput but increases memory use and often worsens single-request latency.
6. **Pin a tested image for production.** Replace `OLLAMA_IMAGE` with a version or digest after validation so upgrades are intentional.

Do not set `HSA_OVERRIDE_GFX_VERSION` by default. It is an unsupported compatibility workaround, not an optimization, and can produce invalid kernels or crashes. Use a recent Ollama ROCm image and compatible host driver/firmware instead. Likewise, do not force a specific Ollama LLM library; let the image select the appropriate ROCm backend.

## Troubleshooting

### Container cannot find or use the GPU

Check host devices first:

```bash
./scripts/check-host.sh
ls -l /dev/kfd /dev/dri
```

If those devices are missing, fix the host amdgpu driver/firmware before changing Docker. Check:

```bash
uname -a
lspci -nnk | grep -A3 -Ei 'VGA|Display'
sudo dmesg | grep -Ei 'amdgpu|kfd|firmware'
docker compose logs ollama
```

If devices exist but permission is denied, confirm group membership and Docker access:

```bash
id
getent group render video docker
docker info
```

### Model runs on CPU or splits between CPU and GPU

```bash
docker compose exec ollama ollama ps
```

Common causes include an unsupported ROCm/gfx1151 combination in the selected image, insufficient memory available for the model and KV cache, or too large a context. Try the 8B smoke-test model, reduce context/parallelism, update to a current ROCm image, and inspect startup logs.

### API works in Docker but not from the host

Confirm the published socket and service health:

```bash
docker compose ps
ss -ltnp | grep 11434
curl --fail http://127.0.0.1:11434/api/tags
```

If `.env` changes `OLLAMA_BIND` or `OLLAMA_PORT`, use the matching host address and port in `OLLAMA_URL` when running `scripts/smoke-test.sh`.

### Remote clients

The default is deliberately host-only. Setting:

```dotenv
OLLAMA_BIND=0.0.0.0
```

exposes Ollama on host network interfaces. The API has no built-in authentication in this deployment. Use a restrictive firewall and, for untrusted networks, a TLS reverse proxy with authentication and authorization. Do not expose port 11434 directly to the public internet.

## Maintenance

```bash
# Follow service logs
make logs

# Show container and loaded-model status
make ps

# Stop the service without deleting downloaded models
make down

# Upgrade deliberately, then repeat the smoke test
docker compose pull
docker compose up -d
make test MODEL=llama3.1:8b
```

Downloaded models remain in the named volume after `make down`. Remove the volume only when all stored models are disposable:

```bash
docker compose down --volumes
```

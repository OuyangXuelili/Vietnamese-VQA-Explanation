FROM python:3.11-slim AS web
WORKDIR /opt/vqa
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 vqa \
    && mkdir -p /cache/hf && chown -R vqa:vqa /cache
COPY pyproject.toml README.md requirements-demo.txt ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY app ./app
RUN pip install --no-cache-dir -r requirements-demo.txt
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/cache/hf \
    XDG_CACHE_HOME=/cache/hf/xdg VQA_DEMO_ASSETS=/assets VQA_DEMO_MODE=replay
USER vqa
EXPOSE 7860
ENTRYPOINT ["python", "scripts/run_demo.py"]
CMD ["--mode", "replay", "--config", "/assets/demo.yaml", "--environment", "/assets/environment.yaml", "--host", "0.0.0.0", "--port", "7860"]

FROM web AS gpu
USER root
COPY requirements-cloud-preference.txt requirements-cloud-demo.txt ./
RUN pip install --no-cache-dir -r requirements-cloud-demo.txt
USER vqa
ENV VQA_DEMO_MODE=live
CMD ["--mode", "live", "--config", "/assets/demo.yaml", "--environment", "/assets/environment.yaml", "--adapter", "/assets/adapter", "--host", "0.0.0.0", "--port", "7860"]

FROM web AS workspace
USER root
COPY requirements-workspace.txt ./
RUN pip install --no-cache-dir -r requirements-workspace.txt
USER vqa
ENTRYPOINT ["python", "app/space/app.py"]
CMD ["--results-only", "--comparison-dir", "/comparison", "--host", "0.0.0.0", "--port", "7860"]

FROM workspace AS workspace_gpu
USER root
COPY requirements-cloud-preference.txt requirements-cloud-demo.txt ./
RUN pip install --no-cache-dir -r requirements-cloud-demo.txt
USER vqa
ENV VQA_DEMO_MODE=live
CMD ["--assets-dir", "/assets", "--comparison-dir", "/comparison", "--host", "0.0.0.0", "--port", "7860"]

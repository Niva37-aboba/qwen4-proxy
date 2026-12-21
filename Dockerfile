FROM ghcr.io/ggml-org/llama.cpp:full-cuda-b13559
ENV PYTHONUNBUFFERED=1
COPY proxy.py /app/proxy.py
ENTRYPOINT ["python3", "/app/proxy.py"]

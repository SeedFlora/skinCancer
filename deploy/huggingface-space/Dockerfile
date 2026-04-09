FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
ENV MODEL_PATH=/app/model/best.pt

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user && mkdir /app && chown user:user /app
USER user
ENV HOME=/home/user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /app

COPY --chown=user requirements.txt /app/requirements.txt
RUN python3 -m pip install --user --no-cache-dir --upgrade pip \
    && python3 -m pip install --user --no-cache-dir -r /app/requirements.txt

COPY --chown=user app.py /app/app.py
COPY --chown=user assets /app/assets
COPY --chown=user model /app/model

EXPOSE 7860

CMD ["python3", "app.py"]

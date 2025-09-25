FROM meihaiyi/blender:blender-3.6-cuda11.7.1-ubuntu20.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip git \
    libgl1 libegl1-mesa && rm -rf /var/lib/apt/lists/*
WORKDIR /boromir

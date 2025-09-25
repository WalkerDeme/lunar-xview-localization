FROM dustynv/l4t-pytorch:r36.4.0
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget curl build-essential cmake python3-dev python3-pip \
    gdal-bin libgdal-dev python3-rasterio libproj-dev libspatialindex-dev \
    libgl1 libegl1-mesa && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir numpy scipy opencv-python-headless pyproj shapely \
    scikit-image tqdm pyyaml einops matplotlib spiceypy
WORKDIR /lunar-xview-localization

# Replication image for ShaoxiongYao/SafeLeafManip (ICRA 2025).
# Build:  docker build -t osrr/shaoxiongyao__safeleafmanip:demo .
# Demo:   docker run --rm --init --gpus all -v "$PWD/out:/out" -u "$(id -u):$(id -g)" \
#             osrr/shaoxiongyao__safeleafmanip:demo
# Args:   "demo" (default, one synthetic scene) or "full" (12 synthetic scenes, all metrics)
# An NVIDIA GPU is required: the released code calls .cuda() unconditionally.
# The authors' demo scene (Box folder in the README) is NOT included: see CLAUDE.md.

FROM python:3.9-slim-bookworm AS octomap
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git libqt5opengl5-dev libqt5svg5-dev && rm -rf /var/lib/apt/lists/*
ENV CXXFLAGS=-std=c++11 MAKEFLAGS=-j2 CMAKE_BUILD_PARALLEL_LEVEL=2
RUN pip install --no-cache-dir "cmake==3.24.0" "setuptools<70" wheel "numpy==1.24.4" "cython<3" "scikit-build" \
    && pip wheel --no-cache-dir --no-deps -w /wheels "octomap-python==1.8.0.post12"

FROM python:3.9-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends \
        git libgl1 libglib2.0-0 libgomp1 libusb-1.0-0 libx11-6 libegl1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=octomap /wheels /wheels
COPY requirements.txt .
# requirements.txt as released, except that octomap-python comes from the wheel built above
RUN pip install --no-cache-dir --find-links /wheels -r requirements.txt && rm -rf /wheels
COPY . .
# submodule ssc_lmap/HortiMapping at the commit recorded by the repository (holds the DeepSDF weights)
RUN rm -rf ssc_lmap/HortiMapping \
    && git clone https://github.com/ShaoxiongYao/HortiMapping.git ssc_lmap/HortiMapping \
    && git -C ssc_lmap/HortiMapping checkout -q af283e56745e158b9a4d57b954da0a7c88683a00 \
    && rm -rf ssc_lmap/HortiMapping/.git
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HOME=/tmp OMP_NUM_THREADS=2 OUT_DIR=/out
RUN useradd -m demo && mkdir -p /out && chown demo /out
USER demo
ENTRYPOINT ["bash", "/app/docker/run_demo.sh"]
CMD ["demo"]

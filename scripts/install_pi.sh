#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/pi-lpr}"
SERVICE_USER="${SERVICE_USER:-${SUDO_USER:-$(whoami)}}"
ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-/opt/onnxruntime}"

sudo apt update
sudo apt install -y \
  build-essential cmake pkg-config git rsync \
  libopencv-dev \
  libboost-system-dev libboost-thread-dev \
  libcurl4-openssl-dev

sudo mkdir -p "$APP_DIR"
sudo rsync -a --delete \
  --exclude build \
  --exclude .git \
  ./ "$APP_DIR/"

if [ ! -f "$APP_DIR/config/lpr.env" ]; then
  sudo cp "$APP_DIR/config/lpr.env.example" "$APP_DIR/config/lpr.env"
fi

if [ ! -f "$ONNXRUNTIME_ROOT/include/onnxruntime_cxx_api.h" ] && [ ! -f "$ONNXRUNTIME_ROOT/include/onnxruntime/core/session/onnxruntime_cxx_api.h" ]; then
  echo "ONNX Runtime headers were not found under $ONNXRUNTIME_ROOT"
  echo "Install ONNX Runtime first, or run this script with ONNXRUNTIME_ROOT=/path/to/onnxruntime"
  exit 1
fi

sudo cmake -S "$APP_DIR" -B "$APP_DIR/build" -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"
sudo cmake --build "$APP_DIR/build" -j"$(nproc)"

sudo sed "s/^User=.*/User=$SERVICE_USER/" "$APP_DIR/deploy/pi-lpr.service" | sudo tee /etc/systemd/system/pi-lpr.service >/dev/null
sudo systemctl daemon-reload

echo
echo "Edit $APP_DIR/config/lpr.env, then run:"
echo "  sudo systemctl enable --now pi-lpr"
echo "UI:"
echo "  http://<raspberry-pi-ip>:8080"

#!/usr/bin/env bash
set -euo pipefail

ORT_VERSION="${ORT_VERSION:-}"
ORT_DIR="${ORT_DIR:-/opt/onnxruntime}"

if [ -z "$ORT_VERSION" ]; then
  echo "Usage:"
  echo "  ORT_VERSION=1.18.1 $0"
  echo
  echo "Pick an ONNX Runtime release that provides linux-aarch64 from:"
  echo "  https://github.com/microsoft/onnxruntime/releases"
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  aarch64|arm64)
    ORT_ARCH="linux-aarch64"
    ;;
  x86_64)
    ORT_ARCH="linux-x64"
    ;;
  *)
    echo "Unsupported architecture: $ARCH"
    echo "For Raspberry Pi, use a 64-bit OS so uname -m returns aarch64."
    exit 1
    ;;
esac

TMP_DIR="$(mktemp -d)"
TARBALL="onnxruntime-${ORT_ARCH}-${ORT_VERSION}.tgz"
URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${TARBALL}"

cd "$TMP_DIR"
echo "Downloading $URL"
wget -O "$TARBALL" "$URL"
tar -xzf "$TARBALL"

sudo rm -rf "$ORT_DIR"
sudo mkdir -p "$ORT_DIR"
sudo rsync -a "onnxruntime-${ORT_ARCH}-${ORT_VERSION}/" "$ORT_DIR/"

echo "$ORT_DIR/lib" | sudo tee /etc/ld.so.conf.d/onnxruntime.conf >/dev/null
sudo ldconfig

echo "ONNX Runtime installed to $ORT_DIR"

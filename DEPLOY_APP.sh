#!/bin/bash
# Deploy Pothole Detection GUI to Raspberry Pi 5
# Run this on your Raspberry Pi 5 with camera module connected

set -e

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║        Pothole Detection - Raspberry Pi 5 Deployment          ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Check if running on Raspberry Pi
echo -e "${BLUE}[1/6]${NC} Checking system..."
if ! grep -q "Raspberry Pi" /proc/device-tree/model 2>/dev/null; then
    echo -e "${YELLOW}⚠ Warning: Not detected as Raspberry Pi${NC}"
    echo "    This script is optimized for Raspberry Pi 5"
fi

# Update system
echo ""
echo -e "${BLUE}[2/6]${NC} Updating system packages..."
sudo apt-get update -qq
sudo apt-get upgrade -y -qq

# Install system dependencies
echo ""
echo -e "${BLUE}[3/6]${NC} Installing system dependencies..."
sudo apt-get install -y -qq \
    python3-pip python3-venv python3-dev \
    libatlas-base-dev libjasper-dev libtiff5 \
    libharfbuzz0 libwebp6 libopenjp2-7 libtiff5 \
    libopenjp2-7-dev libtiff5-dev libharfbuzz0b \
    libwebpdemux0 libwebpmux3 python3-distutils \
    python3-pil python3-numpy libatlas-base-dev \
    libopenblas-dev libblas-dev liblapack-dev

# Create virtual environment
echo ""
echo -e "${BLUE}[4/6]${NC} Setting up Python virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate

# Install Python packages
echo ""
echo -e "${BLUE}[5/6]${NC} Installing Python packages..."
pip install --upgrade pip setuptools wheel -q
pip install -q -r GUI_REQUIREMENTS.txt

# Try to install picamera2 (native support)
echo ""
echo -e "${BLUE}[5.5/6]${NC} Installing picamera2 (optimal for Pi Camera Module)..."
pip install -q picamera2 2>/dev/null || echo -e "${YELLOW}  Note: picamera2 may need system installation${NC}"

# Verify installation
echo ""
echo -e "${BLUE}[6/6]${NC} Verifying installation..."
python3 -c "
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import tkinter as tk
print('✓ All packages imported successfully')
"

echo ""
echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║                  DEPLOYMENT SUCCESSFUL! ✓                    ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""
echo -e "${GREEN}Ready to run Pothole Detection GUI!${NC}"
echo ""
echo "To start the application, run one of:"
echo ""
echo -e "${YELLOW}1. With Pi Camera Module v3 (Recommended):${NC}"
echo "   python3 pothole_gui_picamera2.py"
echo ""
echo -e "${YELLOW}2. With USB/Generic Camera:${NC}"
echo "   python3 pothole_gui.py"
echo ""
echo -e "${YELLOW}3. Automated (with setup):${NC}"
echo "   bash run_gui.sh"
echo ""
echo "The application will open a window with:"
echo "  • Live camera feed"
echo "  • Real-time pothole detection boxes"
echo "  • FPS and detection statistics"
echo "  • Control buttons (Pause, Confidence, Capture, Exit)"
echo ""
echo "For detailed documentation, see: GUI_SETUP.md"
echo ""

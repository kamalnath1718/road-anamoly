#!/bin/bash
# Pothole Detection GUI - Startup Script for Raspberry Pi 5
# This script sets up and runs the pothole detection GUI application

set -e  # Exit on error

echo "================================"
echo "Pothole Detection GUI Launcher"
echo "================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo -e "${YELLOW}Checking Python installation...${NC}"
python3 --version

# Create virtual environment if not exists
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    python3 -m venv venv
fi

# Activate virtual environment
echo -e "${YELLOW}Activating virtual environment...${NC}"
source venv/bin/activate

# Install/upgrade dependencies
echo -e "${YELLOW}Installing required packages...${NC}"
pip install --upgrade pip setuptools wheel
pip install -r GUI_REQUIREMENTS.txt

# Check for model file
if [ ! -f "best_slim.onnx" ]; then
    echo -e "${RED}ERROR: Model file 'best_slim.onnx' not found!${NC}"
    echo "Please ensure best_slim.onnx is in the current directory"
    exit 1
fi

echo -e "${GREEN}✓ All dependencies installed${NC}"
echo ""

# Check for camera
echo -e "${YELLOW}Checking camera connection...${NC}"
libcamera-hello --version 2>/dev/null && echo -e "${GREEN}✓ Camera detected${NC}" || echo -e "${YELLOW}⚠ libcamera not found (non-critical)${NC}"

echo ""
echo -e "${GREEN}Starting Pothole Detection GUI...${NC}"
echo "Camera will be accessed and displayed in real-time"
echo "Controls:"
echo "  - ⏸ Pause: Pause/resume detection"
echo "  - 🎯 Confidence: Adjust detection threshold"
echo "  - ❌ Exit: Close application"
echo ""

# Run the application
python3 pothole_gui.py

# Deactivate virtual environment on exit
deactivate

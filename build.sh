#!/usr/bin/env bash
# Exit on error
set -o errexit

# Install dependencies provided by uv export
pip install -r requirements.txt

# Apply database migrations
python manage.py migrate

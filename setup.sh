#!/bin/bash

# Control Intelligence Engine Setup Script

echo "🚀 Setting up Control Intelligence Engine..."

# Activate virtual environment if it exists
if [ -d "../venv" ]; then
    echo "📦 Activating virtual environment..."
    source ../venv/bin/activate
fi

# Install dependencies
echo "📥 Installing dependencies..."
pip install -r requirements.txt

# Run migrations
echo "🗄️  Running database migrations..."
python manage.py makemigrations
python manage.py migrate

echo "✅ Setup complete!"
echo ""
echo "To start the server, run:"
echo "  python manage.py runserver"
echo ""
echo "Then open your browser to: http://127.0.0.1:8000/"


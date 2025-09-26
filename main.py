from flask import Flask, session, render_template, request, jsonify, redirect, url_for
from flask_session import Session
import os
import json
import shutil
from datetime import timedelta
from app.routes import routes

def create_app():
    """Create and configure the Flask application."""
    app = Flask(__name__, 
                template_folder='app/templates',
                static_folder='app/static')
    
    # App configuration
    app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'your-secret-key-here')
    app.config['SESSION_TYPE'] = 'filesystem'
    app.config['SESSION_PERMANENT'] = False
    app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=24)

    # Register Blueprints
    app.register_blueprint(routes)

    
    return app

# Create the application instance
app = create_app()

if __name__ == '__main__':
    print("=" * 50)
    print("STARTING FINANCE APPLICATION")
    print("=" * 50)
    
    if app is None:
        print("Failed to create app!")
        exit(1)
    
    print("App created successfully, starting server...")
    port = int(os.environ.get('PORT', 5200))
    app.run(host='0.0.0.0', port=port, debug=True)
    


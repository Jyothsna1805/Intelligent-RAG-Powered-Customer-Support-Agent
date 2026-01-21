#!/usr/bin/env python3
"""
Setup script for Customer Support Agent
This script helps set up the environment and install dependencies
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'=' * 50}")
    print(f"🔄 {description}")
    print(f"{'=' * 50}")

    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully!")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error during {description}:")
        print(f"Exit code: {e.returncode}")
        if e.stdout:
            print(f"Output: {e.stdout}")
        if e.stderr:
            print(f"Error: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False

    print(f"✅ Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def create_env_file():
    """Create a sample .env file"""
    env_content = """# Customer Support Agent Configuration
# Copy this file to .env and fill in your API keys

# OpenAI API Key (optional - required for OpenAI embeddings and GPT models)
OPENAI_API_KEY=your_openai_api_key_here

# Other optional configurations
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
VECTOR_STORE_TYPE=faiss
EMBEDDING_MODEL=huggingface
"""

    env_file = Path(".env.example")
    with open(env_file, "w") as f:
        f.write(env_content)

    print("✅ Created .env.example file")
    print("📝 Copy .env.example to .env and add your API keys if needed")


def main():
    """Main setup function"""
    print("🤖 Customer Support Agent Setup")
    print("=" * 50)

    # Check Python version
    if not check_python_version():
        sys.exit(1)

    # Create virtual environment (recommended)
    use_venv = input("\n🐍 Create a virtual environment? (recommended) [Y/n]: ").lower()
    if use_venv != 'n':
        if not run_command("python -m venv venv", "Creating virtual environment"):
            print("⚠️  Continuing without virtual environment...")
        else:
            print("\n📝 To activate the virtual environment:")
            if os.name == 'nt':  # Windows
                print("   venv\\Scripts\\activate")
            else:  # Unix/Linux/Mac
                print("   source venv/bin/activate")

            activate_now = input("\n🔄 Activate virtual environment now? [Y/n]: ").lower()
            if activate_now != 'n':
                if os.name == 'nt':
                    activation_script = "venv\\Scripts\\activate && "
                else:
                    activation_script = "source venv/bin/activate && "
            else:
                activation_script = ""
    else:
        activation_script = ""

    # Upgrade pip
    run_command(f"{activation_script}python -m pip install --upgrade pip", "Upgrading pip")

    # Install requirements
    if not run_command(f"{activation_script}pip install -r requirements.txt", "Installing dependencies"):
        print("\n❌ Failed to install some dependencies.")
        print("💡 Try installing manually:")
        print("   pip install streamlit langchain langchain-community langchain-openai")
        print("   pip install faiss-cpu sentence-transformers pypdf")

        manual_install = input("\n🔧 Try basic installation now? [Y/n]: ").lower()
        if manual_install != 'n':
            basic_deps = [
                "streamlit>=1.28.0",
                "langchain>=0.1.0",
                "langchain-community>=0.0.20",
                "langchain-openai>=0.0.8",
                "faiss-cpu>=1.7.4",
                "sentence-transformers>=2.2.2",
                "pypdf>=4.0.0",
                "python-dotenv>=1.0.0"
            ]

            for dep in basic_deps:
                run_command(f"{activation_script}pip install \"{dep}\"", f"Installing {dep}")

    # Create environment file
    create_env_file()

    # Test installation
    print("\n🧪 Testing installation...")
    test_imports = [
        "streamlit",
        "langchain",
        "langchain_community",
        "sentence_transformers",
        "faiss"
    ]

    failed_imports = []
    for module in test_imports:
        try:
            __import__(module)
            print(f"✅ {module} imported successfully")
        except ImportError as e:
            print(f"❌ Failed to import {module}: {e}")
            failed_imports.append(module)

    if failed_imports:
        print(f"\n⚠️  Some modules failed to import: {', '.join(failed_imports)}")
        print("💡 You may need to install them manually or restart your environment")
    else:
        print("\n🎉 All core modules imported successfully!")

    # Create directories
    print("\n📁 Creating necessary directories...")
    directories = ["temp_uploads", "chroma_db", "logs"]
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")

    # Final instructions
    print("\n" + "=" * 50)
    print("🎉 Setup Complete!")
    print("=" * 50)
    print("\n📋 Next steps:")
    print("1. Activate your virtual environment (if created)")
    print("2. Copy .env.example to .env and add your API keys (optional)")
    print("3. Run the application: streamlit run customer_support_agent.py")
    print("\n🚀 Quick start command:")
    print("   streamlit run customer_support_agent.py")

    # Offer to start the app
    start_app = input("\n🚀 Start the application now? [Y/n]: ").lower()
    if start_app != 'n':
        print("\n🌟 Starting Customer Support Agent...")
        print("📱 The app will open in your browser at http://localhost:8501")
        print("⏹️  Press Ctrl+C to stop the application")

        try:
            subprocess.run(f"{activation_script}streamlit run customer_support_agent.py", shell=True)
        except KeyboardInterrupt:
            print("\n👋 Application stopped. Thank you for using Customer Support Agent!")
        except Exception as e:
            print(f"\n❌ Error starting application: {e}")
            print("💡 Try running manually: streamlit run customer_support_agent.py")


if __name__ == "__main__":
    main()
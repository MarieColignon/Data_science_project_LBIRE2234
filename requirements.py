"""
# Installer les libraires
import subprocess, sys; packages = ["numpy", "pandas", "matplotlib", "pillow", "scikit-learn", "xgboost", "torch"]; [subprocess.check_call([sys.executable, "-m", "pip", "install", p]) for p in packages if __import__("importlib").util.find_spec({"pillow":"PIL", "scikit-learn":"sklearn"}.get(p, p)) is None]
"""

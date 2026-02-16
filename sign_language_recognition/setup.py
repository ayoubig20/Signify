from setuptools import setup, find_packages

setup(
    name="sign_language_recognition",
    version="1.0.0",
    description="Mobile Sign Language Recognition System using hybrid CNN-GRU architecture",
    author="Signify Team",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.12.0",
        "torchvision>=0.13.0",
        "tensorflow>=2.8.0",
        "opencv-python>=4.6.0",
        "mediapipe>=0.8.10",
        "albumentations>=1.3.0",
        "numpy>=1.21.0",
        "pandas>=1.4.0",
        "scikit-learn>=1.1.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "tensorboard>=2.8.0",
        "scipy>=1.8.0",
        "tqdm>=4.64.0",
        "PyYAML>=6.0",
        "Pillow>=9.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black",
            "flake8",
        ],
    },
)

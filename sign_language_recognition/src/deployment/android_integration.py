"""Android deployment integration for sign language recognition.

Provides utilities for preparing the TFLite model for Android deployment,
generating NNAPI delegate configuration, and creating the Android project
structure with proper asset management.
"""

import os
import json
import logging
import shutil
from typing import Optional

logger = logging.getLogger(__name__)


class AndroidDeployer:
    """Android deployment utilities for the sign language recognition model.

    Handles model asset preparation, NNAPI configuration, build file
    generation, and Android project structure setup.

    Args:
        model_path: Path to the TFLite model file.
        android_project_root: Root directory of the Android project.
        app_name: Application name (default 'SignLanguage').
        package_name: Java package name.
    """

    def __init__(
        self,
        model_path: str,
        android_project_root: str = "android_app",
        app_name: str = "SignLanguage",
        package_name: str = "com.signlanguage",
    ):
        self.model_path = model_path
        self.project_root = android_project_root
        self.app_name = app_name
        self.package_name = package_name

    def prepare_assets(self, labels_file: Optional[str] = None) -> str:
        """Copy model and labels to Android assets directory.

        Args:
            labels_file: Path to labels text file (one label per line).

        Returns:
            Path to the assets directory.
        """
        assets_dir = os.path.join(
            self.project_root, "app", "src", "main", "assets"
        )
        os.makedirs(assets_dir, exist_ok=True)

        # Copy model
        if os.path.exists(self.model_path):
            model_dest = os.path.join(assets_dir, "sign_model.tflite")
            shutil.copy2(self.model_path, model_dest)
            size_mb = os.path.getsize(model_dest) / (1024 * 1024)
            logger.info(f"Copied model to {model_dest} ({size_mb:.2f} MB)")
        else:
            logger.warning(f"Model file not found: {self.model_path}")

        # Copy or generate labels file
        labels_dest = os.path.join(assets_dir, "labels.txt")
        if labels_file and os.path.exists(labels_file):
            shutil.copy2(labels_file, labels_dest)
        else:
            # Generate default labels for 500 CSL classes
            with open(labels_dest, "w") as f:
                for i in range(500):
                    f.write(f"sign_{i:03d}\n")
            logger.info(f"Generated default labels file at {labels_dest}")

        return assets_dir

    def generate_model_metadata(self) -> dict:
        """Generate model metadata for Android integration.

        Returns:
            Metadata dictionary with model specifications.
        """
        metadata = {
            "model_name": "sign_language_recognition",
            "model_version": "1.0.0",
            "input_shape": [1, 16, 3, 224, 224],
            "input_type": "float32",
            "output_shape": [1, 500],
            "output_type": "float32",
            "num_classes": 500,
            "num_frames": 16,
            "frame_size": 224,
            "normalization": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
            "nnapi_config": {
                "use_nnapi": True,
                "allow_fp16": True,
                "execution_preference": "fast_single_answer",
            },
        }

        metadata_path = os.path.join(
            self.project_root, "app", "src", "main", "assets", "model_metadata.json"
        )
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Generated model metadata at {metadata_path}")
        return metadata

    def generate_build_gradle(self) -> str:
        """Generate the app-level build.gradle with TFLite dependencies.

        Returns:
            Path to the generated build.gradle file.
        """
        gradle_content = f"""plugins {{
    id 'com.android.application'
}}

android {{
    namespace '{self.package_name}'
    compileSdk 34

    defaultConfig {{
        applicationId "{self.package_name}"
        minSdk 24
        targetSdk 34
        versionCode 1
        versionName "1.0"
    }}

    buildTypes {{
        release {{
            minifyEnabled true
            proguardFiles getDefaultProguardFile('proguard-android-optimize.txt'), 'proguard-rules.pro'
        }}
    }}

    aaptOptions {{
        noCompress "tflite"
    }}

    compileOptions {{
        sourceCompatibility JavaVersion.VERSION_1_8
        targetCompatibility JavaVersion.VERSION_1_8
    }}
}}

dependencies {{
    implementation 'androidx.appcompat:appcompat:1.6.1'
    implementation 'com.google.android.material:material:1.10.0'
    implementation 'androidx.constraintlayout:constraintlayout:2.1.4'

    // CameraX
    def camerax_version = "1.3.0"
    implementation "androidx.camera:camera-core:${{camerax_version}}"
    implementation "androidx.camera:camera-camera2:${{camerax_version}}"
    implementation "androidx.camera:camera-lifecycle:${{camerax_version}}"
    implementation "androidx.camera:camera-view:${{camerax_version}}"

    // TensorFlow Lite
    implementation 'org.tensorflow:tensorflow-lite:2.14.0'
    implementation 'org.tensorflow:tensorflow-lite-gpu:2.14.0'
    implementation 'org.tensorflow:tensorflow-lite-support:0.4.4'

    // NNAPI Delegate
    implementation 'org.tensorflow:tensorflow-lite-gpu-delegate-plugin:0.4.4'
}}
"""
        gradle_path = os.path.join(self.project_root, "app", "build.gradle")
        os.makedirs(os.path.dirname(gradle_path), exist_ok=True)

        with open(gradle_path, "w") as f:
            f.write(gradle_content)

        logger.info(f"Generated build.gradle at {gradle_path}")
        return gradle_path

    def setup_project(self, labels_file: Optional[str] = None) -> dict:
        """Complete Android project setup.

        Creates assets, metadata, and build configuration.

        Args:
            labels_file: Optional path to labels file.

        Returns:
            Setup summary dictionary.
        """
        assets_dir = self.prepare_assets(labels_file)
        metadata = self.generate_model_metadata()
        gradle_path = self.generate_build_gradle()

        return {
            "assets_dir": assets_dir,
            "metadata": metadata,
            "gradle_path": gradle_path,
            "model_path": self.model_path,
        }

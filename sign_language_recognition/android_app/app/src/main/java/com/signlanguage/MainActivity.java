package com.signlanguage;

import android.Manifest;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Main activity for real-time sign language recognition.
 *
 * Manages camera preview, model inference pipeline, and result display.
 * Implements offline on-device inference without network dependency.
 */
public class MainActivity extends AppCompatActivity {

    private static final String TAG = "SignLanguage";
    private static final int CAMERA_PERMISSION_REQUEST = 100;

    private PreviewView previewView;
    private TextView resultText;
    private TextView confidenceText;
    private TextView fpsText;
    private TextView latencyText;

    private ModelInference modelInference;
    private CameraPreview cameraPreview;
    private PerformanceMonitor performanceMonitor;
    private ExecutorService analysisExecutor;

    private List<String> labels;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        initializeViews();
        loadLabels();

        modelInference = new ModelInference(this);
        performanceMonitor = new PerformanceMonitor();
        analysisExecutor = Executors.newSingleThreadExecutor();

        if (checkCameraPermission()) {
            startCamera();
        } else {
            requestCameraPermission();
        }
    }

    private void initializeViews() {
        previewView = findViewById(R.id.preview_view);
        resultText = findViewById(R.id.result_text);
        confidenceText = findViewById(R.id.confidence_text);
        fpsText = findViewById(R.id.fps_text);
        latencyText = findViewById(R.id.latency_text);
    }

    private void loadLabels() {
        labels = new ArrayList<>();
        try {
            BufferedReader reader = new BufferedReader(
                new InputStreamReader(getAssets().open("labels.txt"))
            );
            String line;
            while ((line = reader.readLine()) != null) {
                labels.add(line.trim());
            }
            reader.close();
            Log.i(TAG, "Loaded " + labels.size() + " labels");
        } catch (IOException e) {
            Log.e(TAG, "Failed to load labels", e);
            // Generate default labels
            for (int i = 0; i < 500; i++) {
                labels.add("Sign " + i);
            }
        }
    }

    private boolean checkCameraPermission() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED;
    }

    private void requestCameraPermission() {
        ActivityCompat.requestPermissions(
            this,
            new String[]{Manifest.permission.CAMERA},
            CAMERA_PERMISSION_REQUEST
        );
    }

    @Override
    public void onRequestPermissionsResult(
        int requestCode,
        @NonNull String[] permissions,
        @NonNull int[] grantResults
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == CAMERA_PERMISSION_REQUEST) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                startCamera();
            } else {
                Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show();
            }
        }
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> cameraProviderFuture =
            ProcessCameraProvider.getInstance(this);

        cameraProviderFuture.addListener(() -> {
            try {
                ProcessCameraProvider cameraProvider = cameraProviderFuture.get();
                bindCameraUseCases(cameraProvider);
            } catch (ExecutionException | InterruptedException e) {
                Log.e(TAG, "Failed to start camera", e);
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void bindCameraUseCases(ProcessCameraProvider cameraProvider) {
        // Preview use case
        Preview preview = new Preview.Builder().build();
        preview.setSurfaceProvider(previewView.getSurfaceProvider());

        // Image analysis use case for inference
        ImageAnalysis imageAnalysis = new ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build();

        cameraPreview = new CameraPreview(modelInference, performanceMonitor);
        imageAnalysis.setAnalyzer(analysisExecutor, cameraPreview);

        // Set result callback
        cameraPreview.setResultCallback((result, confidence, latency) -> {
            runOnUiThread(() -> updateUI(result, confidence, latency));
        });

        // Select front camera for sign language capture
        CameraSelector cameraSelector = new CameraSelector.Builder()
            .requireLensFacing(CameraSelector.LENS_FACING_FRONT)
            .build();

        try {
            cameraProvider.unbindAll();
            cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis);
            Log.i(TAG, "Camera bound successfully");
        } catch (Exception e) {
            Log.e(TAG, "Failed to bind camera use cases", e);
        }
    }

    private void updateUI(int classIndex, float confidence, long latencyMs) {
        String label = (classIndex >= 0 && classIndex < labels.size())
            ? labels.get(classIndex) : "Unknown";

        resultText.setText(label);
        confidenceText.setText(String.format("Confidence: %.1f%%", confidence * 100));
        latencyText.setText(String.format("Latency: %d ms", latencyMs));

        float fps = performanceMonitor.getCurrentFps();
        fpsText.setText(String.format("FPS: %.1f", fps));

        // Accessibility: announce result for screen readers
        resultText.announceForAccessibility(label);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (modelInference != null) {
            modelInference.close();
        }
        if (analysisExecutor != null) {
            analysisExecutor.shutdown();
        }
    }
}

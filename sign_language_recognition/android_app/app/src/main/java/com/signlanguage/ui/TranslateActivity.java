package com.signlanguage.ui;

import android.Manifest;
import android.animation.ObjectAnimator;
import android.animation.ValueAnimator;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.view.animation.AccelerateDecelerateInterpolator;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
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
import com.signlanguage.CameraPreview;
import com.signlanguage.ModelInference;
import com.signlanguage.PerformanceMonitor;
import com.signlanguage.R;
import com.signlanguage.tts.TextToSpeechManager;
import com.signlanguage.utils.TranslationHistory;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Main translation screen with camera preview and real-time
 * sign language recognition with text and speech output.
 */
public class TranslateActivity extends AppCompatActivity {

    private static final String TAG = "TranslateActivity";
    private static final int CAMERA_PERMISSION_CODE = 100;

    // UI elements
    private PreviewView cameraPreview;
    private TextView textTranslation;
    private TextView textConfidence;
    private TextView textFps;
    private TextView textLatency;
    private ProgressBar confidenceBar;
    private LinearLayout confidenceContainer;
    private LinearLayout recordingIndicator;
    private LinearLayout perfOverlay;
    private ImageButton btnRecord;
    private View recordingDot;

    // Core components
    private ModelInference modelInference;
    private CameraPreview cameraAnalyzer;
    private PerformanceMonitor performanceMonitor;
    private TextToSpeechManager ttsManager;
    private TranslationHistory translationHistory;
    private ExecutorService analysisExecutor;

    // State
    private boolean isRecording = false;
    private List<String> labels;
    private StringBuilder translationBuffer = new StringBuilder();
    private SharedPreferences prefs;

    // Recording dot blink animation
    private ObjectAnimator blinkAnimator;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_translate);

        prefs = getSharedPreferences("signify_prefs", MODE_PRIVATE);
        translationHistory = new TranslationHistory(this);

        initViews();
        loadLabels();

        ttsManager = new TextToSpeechManager(this);
        performanceMonitor = new PerformanceMonitor();
        analysisExecutor = Executors.newSingleThreadExecutor();

        // Check perf overlay preference
        boolean showPerf = prefs.getBoolean("show_perf_overlay", false);
        perfOverlay.setVisibility(showPerf ? View.VISIBLE : View.GONE);

        if (hasCameraPermission()) {
            initModelAndCamera();
        } else {
            requestCameraPermission();
        }
    }

    private void initViews() {
        cameraPreview = findViewById(R.id.camera_preview);
        textTranslation = findViewById(R.id.text_translation);
        textConfidence = findViewById(R.id.text_confidence);
        textFps = findViewById(R.id.text_fps);
        textLatency = findViewById(R.id.text_latency);
        confidenceBar = findViewById(R.id.confidence_bar);
        confidenceContainer = findViewById(R.id.confidence_container);
        recordingIndicator = findViewById(R.id.recording_indicator);
        perfOverlay = findViewById(R.id.perf_overlay);
        btnRecord = findViewById(R.id.btn_record);
        recordingDot = findViewById(R.id.recording_dot);

        // Back button
        findViewById(R.id.btn_back).setOnClickListener(v -> finish());

        // Record button
        btnRecord.setOnClickListener(v -> toggleRecording());

        // Speak button
        findViewById(R.id.btn_speak).setOnClickListener(v -> {
            String text = textTranslation.getText().toString();
            if (!text.isEmpty() && !text.equals(getString(R.string.tap_to_start))) {
                ttsManager.speak(text);
            }
        });

        // Copy button
        findViewById(R.id.btn_copy).setOnClickListener(v -> {
            String text = textTranslation.getText().toString();
            if (!text.isEmpty() && !text.equals(getString(R.string.tap_to_start))) {
                ClipboardManager clipboard = (ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
                clipboard.setPrimaryClip(ClipData.newPlainText("Signify Translation", text));
                Toast.makeText(this, "Copied to clipboard", Toast.LENGTH_SHORT).show();
            }
        });

        // Clear button
        findViewById(R.id.btn_clear).setOnClickListener(v -> {
            translationBuffer.setLength(0);
            textTranslation.setText(getString(R.string.tap_to_start));
            confidenceContainer.setVisibility(View.GONE);
        });

        // Setup blink animation for recording dot
        blinkAnimator = ObjectAnimator.ofFloat(recordingDot, "alpha", 1f, 0.2f);
        blinkAnimator.setDuration(600);
        blinkAnimator.setRepeatMode(ValueAnimator.REVERSE);
        blinkAnimator.setRepeatCount(ValueAnimator.INFINITE);
        blinkAnimator.setInterpolator(new AccelerateDecelerateInterpolator());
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
            Log.w(TAG, "labels.txt not found, generating defaults");
            for (int i = 0; i < 500; i++) {
                labels.add("Sign " + i);
            }
        }
    }

    private void initModelAndCamera() {
        modelInference = new ModelInference(this);
        startCamera();
    }

    private void toggleRecording() {
        isRecording = !isRecording;

        if (isRecording) {
            btnRecord.setBackground(getDrawable(R.drawable.bg_record_button_active));
            recordingIndicator.setVisibility(View.VISIBLE);
            blinkAnimator.start();
            textTranslation.setText(getString(R.string.processing));

            // Enable frame analysis
            if (cameraAnalyzer != null) {
                cameraAnalyzer.setRecording(true);
            }
        } else {
            btnRecord.setBackground(getDrawable(R.drawable.bg_record_button));
            recordingIndicator.setVisibility(View.GONE);
            blinkAnimator.cancel();
            recordingDot.setAlpha(1f);

            // Disable frame analysis
            if (cameraAnalyzer != null) {
                cameraAnalyzer.setRecording(false);
            }

            // Save to history if we have a translation
            String translation = textTranslation.getText().toString();
            if (!translation.isEmpty()
                && !translation.equals(getString(R.string.tap_to_start))
                && !translation.equals(getString(R.string.processing))) {
                translationHistory.addEntry(translation, 0.9f, 0);

                // Auto-speak if enabled
                boolean autoSpeak = prefs.getBoolean("auto_speak", false);
                if (autoSpeak) {
                    ttsManager.speak(translation);
                }
            }
        }
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> future =
            ProcessCameraProvider.getInstance(this);

        future.addListener(() -> {
            try {
                ProcessCameraProvider provider = future.get();
                bindCamera(provider);
            } catch (ExecutionException | InterruptedException e) {
                Log.e(TAG, "Camera init failed", e);
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void bindCamera(ProcessCameraProvider provider) {
        Preview preview = new Preview.Builder().build();
        preview.setSurfaceProvider(cameraPreview.getSurfaceProvider());

        ImageAnalysis analysis = new ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build();

        cameraAnalyzer = new CameraPreview(modelInference, performanceMonitor);
        cameraAnalyzer.setResultCallback((classIndex, confidence, latency) -> {
            runOnUiThread(() -> onInferenceResult(classIndex, confidence, latency));
        });

        analysis.setAnalyzer(analysisExecutor, cameraAnalyzer);

        CameraSelector selector = new CameraSelector.Builder()
            .requireLensFacing(CameraSelector.LENS_FACING_FRONT)
            .build();

        try {
            provider.unbindAll();
            provider.bindToLifecycle(this, selector, preview, analysis);
        } catch (Exception e) {
            Log.e(TAG, "Camera bind failed", e);
        }
    }

    private void onInferenceResult(int classIndex, float confidence, long latencyMs) {
        if (!isRecording) return;

        // Update translation text
        String label = (classIndex >= 0 && classIndex < labels.size())
            ? labels.get(classIndex) : "Unknown";

        translationBuffer.setLength(0);
        translationBuffer.append(label);
        textTranslation.setText(label);

        // Update confidence
        int confidencePct = Math.round(confidence * 100);
        confidenceContainer.setVisibility(View.VISIBLE);
        confidenceBar.setProgress(confidencePct);
        textConfidence.setText(confidencePct + "%");

        // Color-code confidence
        if (confidencePct >= 80) {
            textConfidence.setTextColor(getColor(R.color.success));
            confidenceBar.setProgressTintList(
                android.content.res.ColorStateList.valueOf(getColor(R.color.success)));
        } else if (confidencePct >= 50) {
            textConfidence.setTextColor(getColor(R.color.warning));
            confidenceBar.setProgressTintList(
                android.content.res.ColorStateList.valueOf(getColor(R.color.warning)));
        } else {
            textConfidence.setTextColor(getColor(R.color.error));
            confidenceBar.setProgressTintList(
                android.content.res.ColorStateList.valueOf(getColor(R.color.error)));
        }

        // Update perf overlay
        if (perfOverlay.getVisibility() == View.VISIBLE) {
            textFps.setText(String.format("FPS: %.1f", performanceMonitor.getCurrentFps()));
            textLatency.setText(String.format("Lat: %d ms", latencyMs));
        }

        // Accessibility announcement
        textTranslation.announceForAccessibility(label);
    }

    // --- Permissions ---

    private boolean hasCameraPermission() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED;
    }

    private void requestCameraPermission() {
        ActivityCompat.requestPermissions(this,
            new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION_CODE);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions,
                                           @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == CAMERA_PERMISSION_CODE) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                initModelAndCamera();
            } else {
                Toast.makeText(this, "Camera permission is required", Toast.LENGTH_LONG).show();
                finish();
            }
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (ttsManager != null) ttsManager.shutdown();
        if (modelInference != null) modelInference.close();
        if (analysisExecutor != null) analysisExecutor.shutdown();
    }
}

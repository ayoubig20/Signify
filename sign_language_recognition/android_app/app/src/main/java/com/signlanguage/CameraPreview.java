package com.signlanguage;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.graphics.YuvImage;
import android.util.Log;

import androidx.annotation.NonNull;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

/**
 * Camera frame analyzer for sign language recognition.
 *
 * Collects frames from the camera preview, manages a frame buffer for
 * temporal sequence construction, and triggers model inference when
 * enough frames are collected. Supports a recording toggle.
 */
public class CameraPreview implements ImageAnalysis.Analyzer {

    private static final String TAG = "CameraPreview";
    private static final int NUM_FRAMES = 16;
    private static final int TARGET_SIZE = 224;
    private static final int FRAME_SKIP = 2;

    private final ModelInference modelInference;
    private final PerformanceMonitor performanceMonitor;
    private final List<float[]> frameBuffer;

    private ResultCallback resultCallback;
    private int frameCount = 0;
    private volatile boolean isRecording = false;

    // ImageNet normalization constants
    private static final float[] MEAN = {0.485f, 0.456f, 0.406f};
    private static final float[] STD = {0.229f, 0.224f, 0.225f};

    /**
     * Callback interface for inference results.
     */
    public interface ResultCallback {
        void onResult(int classIndex, float confidence, long latencyMs);
    }

    public CameraPreview(ModelInference modelInference, PerformanceMonitor monitor) {
        this.modelInference = modelInference;
        this.performanceMonitor = monitor;
        this.frameBuffer = new ArrayList<>();
    }

    public void setResultCallback(ResultCallback callback) {
        this.resultCallback = callback;
    }

    /**
     * Enable or disable frame collection for inference.
     */
    public void setRecording(boolean recording) {
        this.isRecording = recording;
        if (!recording) {
            synchronized (frameBuffer) {
                frameBuffer.clear();
            }
        }
    }

    @Override
    public void analyze(@NonNull ImageProxy image) {
        frameCount++;

        // Only collect frames when recording is active
        if (!isRecording || frameCount % FRAME_SKIP != 0) {
            image.close();
            return;
        }

        try {
            float[] processedFrame = preprocessFrame(image);
            if (processedFrame != null) {
                synchronized (frameBuffer) {
                    frameBuffer.add(processedFrame);

                    if (frameBuffer.size() >= NUM_FRAMES) {
                        runInference();
                    }
                }
            }
        } catch (Exception e) {
            Log.e(TAG, "Frame analysis error", e);
        } finally {
            image.close();
        }
    }

    private float[] preprocessFrame(ImageProxy image) {
        try {
            Bitmap bitmap = imageToBitmap(image);
            if (bitmap == null) return null;

            Bitmap resized = Bitmap.createScaledBitmap(bitmap, TARGET_SIZE, TARGET_SIZE, true);

            float[] result = new float[3 * TARGET_SIZE * TARGET_SIZE];
            int[] pixels = new int[TARGET_SIZE * TARGET_SIZE];
            resized.getPixels(pixels, 0, TARGET_SIZE, 0, 0, TARGET_SIZE, TARGET_SIZE);

            for (int i = 0; i < pixels.length; i++) {
                int pixel = pixels[i];
                float r = ((pixel >> 16) & 0xFF) / 255.0f;
                float g = ((pixel >> 8) & 0xFF) / 255.0f;
                float b = (pixel & 0xFF) / 255.0f;

                result[i] = (r - MEAN[0]) / STD[0];
                result[TARGET_SIZE * TARGET_SIZE + i] = (g - MEAN[1]) / STD[1];
                result[2 * TARGET_SIZE * TARGET_SIZE + i] = (b - MEAN[2]) / STD[2];
            }

            if (!bitmap.isRecycled()) bitmap.recycle();
            if (!resized.isRecycled()) resized.recycle();

            return result;
        } catch (Exception e) {
            Log.e(TAG, "Frame preprocessing error", e);
            return null;
        }
    }

    private Bitmap imageToBitmap(ImageProxy image) {
        ImageProxy.PlaneProxy[] planes = image.getPlanes();
        if (planes.length == 0) return null;

        ByteBuffer yBuffer = planes[0].getBuffer();
        ByteBuffer uBuffer = planes[1].getBuffer();
        ByteBuffer vBuffer = planes[2].getBuffer();

        int ySize = yBuffer.remaining();
        int uSize = uBuffer.remaining();
        int vSize = vBuffer.remaining();

        byte[] nv21 = new byte[ySize + uSize + vSize];
        yBuffer.get(nv21, 0, ySize);
        vBuffer.get(nv21, ySize, vSize);
        uBuffer.get(nv21, ySize + vSize, uSize);

        YuvImage yuvImage = new YuvImage(
            nv21, ImageFormat.NV21,
            image.getWidth(), image.getHeight(), null
        );

        ByteArrayOutputStream out = new ByteArrayOutputStream();
        yuvImage.compressToJpeg(
            new Rect(0, 0, image.getWidth(), image.getHeight()),
            80, out
        );

        byte[] imageBytes = out.toByteArray();
        return BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.length);
    }

    private void runInference() {
        // Take the last NUM_FRAMES frames
        List<float[]> inputFrames = new ArrayList<>(
            frameBuffer.subList(frameBuffer.size() - NUM_FRAMES, frameBuffer.size())
        );

        // Keep overlap frames
        while (frameBuffer.size() > NUM_FRAMES / 2) {
            frameBuffer.remove(0);
        }

        // Flatten to model input format
        int frameSize = 3 * TARGET_SIZE * TARGET_SIZE;
        float[] modelInput = new float[NUM_FRAMES * frameSize];

        for (int t = 0; t < NUM_FRAMES; t++) {
            System.arraycopy(inputFrames.get(t), 0, modelInput, t * frameSize, frameSize);
        }

        long startTime = System.currentTimeMillis();
        ModelInference.InferenceResult result = modelInference.runInference(modelInput);
        long latency = System.currentTimeMillis() - startTime;

        performanceMonitor.recordInference(latency);

        if (resultCallback != null && result != null) {
            resultCallback.onResult(result.classIndex, result.confidence, latency);
        }
    }
}

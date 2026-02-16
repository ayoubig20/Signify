package com.signlanguage;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.util.Log;

import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.gpu.CompatibilityList;
import org.tensorflow.lite.gpu.GpuDelegate;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;

/**
 * TFLite model inference engine for sign language recognition.
 *
 * Loads the TFLite model, configures hardware acceleration (GPU/NNAPI),
 * and runs inference on preprocessed video frame sequences.
 */
public class ModelInference {

    private static final String TAG = "ModelInference";
    private static final String MODEL_PATH = "sign_model.tflite";

    private static final int NUM_FRAMES = 16;
    private static final int NUM_CHANNELS = 3;
    private static final int FRAME_HEIGHT = 224;
    private static final int FRAME_WIDTH = 224;
    private static final int NUM_CLASSES = 500;

    private Interpreter interpreter;
    private GpuDelegate gpuDelegate;
    private boolean useGpu = false;

    /**
     * Result container for model inference.
     */
    public static class InferenceResult {
        public final int classIndex;
        public final float confidence;
        public final float[] probabilities;

        public InferenceResult(int classIndex, float confidence, float[] probabilities) {
            this.classIndex = classIndex;
            this.confidence = confidence;
            this.probabilities = probabilities;
        }
    }

    public ModelInference(Context context) {
        try {
            initializeInterpreter(context);
            Log.i(TAG, "Model loaded successfully (GPU: " + useGpu + ")");
        } catch (IOException e) {
            Log.e(TAG, "Failed to load model", e);
        }
    }

    private void initializeInterpreter(Context context) throws IOException {
        MappedByteBuffer modelBuffer = loadModelFile(context);

        Interpreter.Options options = new Interpreter.Options();
        options.setNumThreads(4);

        // Try GPU delegate first
        CompatibilityList compatList = new CompatibilityList();
        if (compatList.isDelegateSupportedOnThisDevice()) {
            GpuDelegate.Options gpuOptions = new GpuDelegate.Options();
            gpuOptions.setPrecisionLossAllowed(true);  // Allow FP16
            gpuDelegate = new GpuDelegate(gpuOptions);
            options.addDelegate(gpuDelegate);
            useGpu = true;
            Log.i(TAG, "GPU delegate enabled");
        } else {
            // Fall back to NNAPI
            options.setUseNNAPI(true);
            Log.i(TAG, "NNAPI delegate enabled");
        }

        interpreter = new Interpreter(modelBuffer, options);
    }

    private MappedByteBuffer loadModelFile(Context context) throws IOException {
        AssetFileDescriptor fileDescriptor = context.getAssets().openFd(MODEL_PATH);
        FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = fileDescriptor.getStartOffset();
        long declaredLength = fileDescriptor.getDeclaredLength();
        MappedByteBuffer buffer = fileChannel.map(
            FileChannel.MapMode.READ_ONLY, startOffset, declaredLength
        );
        inputStream.close();
        return buffer;
    }

    /**
     * Run inference on preprocessed frame sequence.
     *
     * @param inputData Flattened input array of shape (T * C * H * W).
     * @return InferenceResult with predicted class and confidence.
     */
    public InferenceResult runInference(float[] inputData) {
        if (interpreter == null) {
            Log.e(TAG, "Interpreter not initialized");
            return null;
        }

        try {
            // Prepare input buffer: (1, T, C, H, W)
            int inputSize = NUM_FRAMES * NUM_CHANNELS * FRAME_HEIGHT * FRAME_WIDTH;
            ByteBuffer inputBuffer = ByteBuffer.allocateDirect(inputSize * 4);
            inputBuffer.order(ByteOrder.nativeOrder());

            for (float value : inputData) {
                inputBuffer.putFloat(value);
            }
            inputBuffer.rewind();

            // Prepare output buffer: (1, NUM_CLASSES)
            float[][] output = new float[1][NUM_CLASSES];

            // Run inference
            interpreter.run(inputBuffer, output);

            // Find prediction with highest confidence
            float[] probabilities = output[0];
            int bestIndex = 0;
            float bestScore = probabilities[0];

            for (int i = 1; i < NUM_CLASSES; i++) {
                if (probabilities[i] > bestScore) {
                    bestScore = probabilities[i];
                    bestIndex = i;
                }
            }

            // Apply softmax for confidence score
            float sumExp = 0;
            float maxLogit = bestScore;
            for (float p : probabilities) {
                sumExp += Math.exp(p - maxLogit);
            }
            float confidence = (float) (1.0 / sumExp);

            return new InferenceResult(bestIndex, confidence, probabilities);

        } catch (Exception e) {
            Log.e(TAG, "Inference error", e);
            return null;
        }
    }

    /**
     * Get model input tensor shape information.
     */
    public int[] getInputShape() {
        if (interpreter != null) {
            return interpreter.getInputTensor(0).shape();
        }
        return new int[]{1, NUM_FRAMES, NUM_CHANNELS, FRAME_HEIGHT, FRAME_WIDTH};
    }

    /**
     * Check if GPU acceleration is active.
     */
    public boolean isGpuEnabled() {
        return useGpu;
    }

    /**
     * Release resources.
     */
    public void close() {
        if (interpreter != null) {
            interpreter.close();
            interpreter = null;
        }
        if (gpuDelegate != null) {
            gpuDelegate.close();
            gpuDelegate = null;
        }
    }
}

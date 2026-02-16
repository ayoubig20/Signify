package com.signlanguage;

import android.os.BatteryManager;
import android.util.Log;

import java.util.LinkedList;

/**
 * Performance monitoring for real-time sign language recognition.
 *
 * Tracks FPS, inference latency, thermal state, and provides
 * performance statistics for the mobile deployment.
 */
public class PerformanceMonitor {

    private static final String TAG = "PerfMonitor";
    private static final int WINDOW_SIZE = 30;  // Rolling window for FPS calculation

    private final LinkedList<Long> inferenceTimestamps;
    private final LinkedList<Long> latencies;

    private long totalInferences;
    private long totalLatencyMs;
    private long minLatencyMs;
    private long maxLatencyMs;

    public PerformanceMonitor() {
        inferenceTimestamps = new LinkedList<>();
        latencies = new LinkedList<>();
        totalInferences = 0;
        totalLatencyMs = 0;
        minLatencyMs = Long.MAX_VALUE;
        maxLatencyMs = 0;
    }

    /**
     * Record a completed inference with its latency.
     *
     * @param latencyMs Inference latency in milliseconds.
     */
    public void recordInference(long latencyMs) {
        long now = System.currentTimeMillis();

        // Update rolling windows
        inferenceTimestamps.add(now);
        latencies.add(latencyMs);

        while (inferenceTimestamps.size() > WINDOW_SIZE) {
            inferenceTimestamps.removeFirst();
        }
        while (latencies.size() > WINDOW_SIZE) {
            latencies.removeFirst();
        }

        // Update cumulative stats
        totalInferences++;
        totalLatencyMs += latencyMs;
        minLatencyMs = Math.min(minLatencyMs, latencyMs);
        maxLatencyMs = Math.max(maxLatencyMs, latencyMs);
    }

    /**
     * Get current FPS based on rolling window.
     */
    public float getCurrentFps() {
        if (inferenceTimestamps.size() < 2) return 0;

        long elapsed = inferenceTimestamps.getLast() - inferenceTimestamps.getFirst();
        if (elapsed <= 0) return 0;

        return (inferenceTimestamps.size() - 1) * 1000.0f / elapsed;
    }

    /**
     * Get average latency from rolling window.
     */
    public float getAverageLatency() {
        if (latencies.isEmpty()) return 0;

        long sum = 0;
        for (long l : latencies) {
            sum += l;
        }
        return (float) sum / latencies.size();
    }

    /**
     * Get comprehensive performance statistics.
     */
    public PerformanceStats getStats() {
        return new PerformanceStats(
            getCurrentFps(),
            getAverageLatency(),
            minLatencyMs == Long.MAX_VALUE ? 0 : minLatencyMs,
            maxLatencyMs,
            totalInferences,
            totalLatencyMs
        );
    }

    /**
     * Reset all performance counters.
     */
    public void reset() {
        inferenceTimestamps.clear();
        latencies.clear();
        totalInferences = 0;
        totalLatencyMs = 0;
        minLatencyMs = Long.MAX_VALUE;
        maxLatencyMs = 0;
    }

    /**
     * Container for performance statistics snapshot.
     */
    public static class PerformanceStats {
        public final float fps;
        public final float avgLatencyMs;
        public final long minLatencyMs;
        public final long maxLatencyMs;
        public final long totalInferences;
        public final long totalLatencyMs;

        public PerformanceStats(
            float fps,
            float avgLatencyMs,
            long minLatencyMs,
            long maxLatencyMs,
            long totalInferences,
            long totalLatencyMs
        ) {
            this.fps = fps;
            this.avgLatencyMs = avgLatencyMs;
            this.minLatencyMs = minLatencyMs;
            this.maxLatencyMs = maxLatencyMs;
            this.totalInferences = totalInferences;
            this.totalLatencyMs = totalLatencyMs;
        }

        @Override
        public String toString() {
            return String.format(
                "FPS: %.1f | Avg Latency: %.1f ms | Min: %d ms | Max: %d ms | Total: %d",
                fps, avgLatencyMs, minLatencyMs, maxLatencyMs, totalInferences
            );
        }
    }
}

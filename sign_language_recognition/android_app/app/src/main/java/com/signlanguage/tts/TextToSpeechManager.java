package com.signlanguage.tts;

import android.content.Context;
import android.speech.tts.TextToSpeech;
import android.util.Log;

import java.util.Locale;

/**
 * Text-to-Speech manager for speaking translations aloud.
 * Provides accessible audio output of recognized sign language.
 */
public class TextToSpeechManager implements TextToSpeech.OnInitListener {

    private static final String TAG = "TTS";

    private TextToSpeech tts;
    private boolean isReady = false;

    public TextToSpeechManager(Context context) {
        tts = new TextToSpeech(context, this);
    }

    @Override
    public void onInit(int status) {
        if (status == TextToSpeech.SUCCESS) {
            int result = tts.setLanguage(Locale.US);
            if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                // Try English as fallback
                tts.setLanguage(Locale.ENGLISH);
                Log.w(TAG, "US English not available, using default English");
            }
            tts.setSpeechRate(0.9f);
            tts.setPitch(1.0f);
            isReady = true;
            Log.i(TAG, "TTS initialized successfully");
        } else {
            Log.e(TAG, "TTS initialization failed with status: " + status);
        }
    }

    /**
     * Speak the given text aloud.
     *
     * @param text Text to speak.
     */
    public void speak(String text) {
        if (isReady && tts != null && text != null && !text.isEmpty()) {
            tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "signify_tts");
        }
    }

    /**
     * Speak text, adding to queue instead of replacing.
     *
     * @param text Text to append to speech queue.
     */
    public void speakAdd(String text) {
        if (isReady && tts != null && text != null && !text.isEmpty()) {
            tts.speak(text, TextToSpeech.QUEUE_ADD, null, "signify_tts_add");
        }
    }

    /**
     * Stop any ongoing speech.
     */
    public void stop() {
        if (tts != null) {
            tts.stop();
        }
    }

    /**
     * Check if TTS is currently speaking.
     */
    public boolean isSpeaking() {
        return tts != null && tts.isSpeaking();
    }

    /**
     * Release TTS resources.
     */
    public void shutdown() {
        if (tts != null) {
            tts.stop();
            tts.shutdown();
            tts = null;
            isReady = false;
        }
    }
}

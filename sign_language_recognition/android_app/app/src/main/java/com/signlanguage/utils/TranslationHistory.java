package com.signlanguage.utils;

import android.content.Context;
import android.content.SharedPreferences;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * Local translation history storage using SharedPreferences.
 * Stores translation entries as JSON for persistence across sessions.
 */
public class TranslationHistory {

    private static final String PREFS_NAME = "signify_history";
    private static final String KEY_HISTORY = "translation_history";
    private static final int MAX_ENTRIES = 100;

    private final SharedPreferences prefs;

    public static class Entry {
        public final String translation;
        public final float confidence;
        public final String timestamp;
        public final int classIndex;

        public Entry(String translation, float confidence, String timestamp, int classIndex) {
            this.translation = translation;
            this.confidence = confidence;
            this.timestamp = timestamp;
            this.classIndex = classIndex;
        }

        public JSONObject toJson() throws JSONException {
            JSONObject obj = new JSONObject();
            obj.put("translation", translation);
            obj.put("confidence", confidence);
            obj.put("timestamp", timestamp);
            obj.put("classIndex", classIndex);
            return obj;
        }

        public static Entry fromJson(JSONObject obj) throws JSONException {
            return new Entry(
                obj.getString("translation"),
                (float) obj.getDouble("confidence"),
                obj.getString("timestamp"),
                obj.getInt("classIndex")
            );
        }
    }

    public TranslationHistory(Context context) {
        prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
    }

    public void addEntry(String translation, float confidence, int classIndex) {
        String timestamp = new SimpleDateFormat("MMM dd, HH:mm", Locale.getDefault())
            .format(new Date());

        Entry entry = new Entry(translation, confidence, timestamp, classIndex);

        List<Entry> entries = getAll();
        entries.add(0, entry); // Add to front

        // Trim to max size
        while (entries.size() > MAX_ENTRIES) {
            entries.remove(entries.size() - 1);
        }

        saveAll(entries);
    }

    public List<Entry> getAll() {
        String json = prefs.getString(KEY_HISTORY, "[]");
        List<Entry> entries = new ArrayList<>();

        try {
            JSONArray array = new JSONArray(json);
            for (int i = 0; i < array.length(); i++) {
                entries.add(Entry.fromJson(array.getJSONObject(i)));
            }
        } catch (JSONException e) {
            // Return empty list on parse error
        }

        return entries;
    }

    public List<Entry> getRecent(int count) {
        List<Entry> all = getAll();
        return all.subList(0, Math.min(count, all.size()));
    }

    public void clearAll() {
        prefs.edit().remove(KEY_HISTORY).apply();
    }

    private void saveAll(List<Entry> entries) {
        JSONArray array = new JSONArray();
        for (Entry entry : entries) {
            try {
                array.put(entry.toJson());
            } catch (JSONException e) {
                // Skip malformed entries
            }
        }
        prefs.edit().putString(KEY_HISTORY, array.toString()).apply();
    }
}

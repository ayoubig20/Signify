package com.signlanguage.ui;

import android.content.Intent;
import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;
import androidx.recyclerview.widget.LinearLayoutManager;
import androidx.recyclerview.widget.RecyclerView;

import com.google.android.material.bottomnavigation.BottomNavigationView;
import com.signlanguage.R;
import com.signlanguage.tts.TextToSpeechManager;
import com.signlanguage.utils.TranslationHistory;

import java.util.List;

/**
 * History screen displaying all past translations with
 * option to speak individual entries and clear history.
 */
public class HistoryActivity extends AppCompatActivity {

    private RecyclerView recyclerView;
    private LinearLayout emptyState;
    private TranslationHistory history;
    private TextToSpeechManager ttsManager;
    private HistoryAdapter adapter;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_history);

        history = new TranslationHistory(this);
        ttsManager = new TextToSpeechManager(this);

        recyclerView = findViewById(R.id.recycler_history);
        emptyState = findViewById(R.id.empty_state);

        recyclerView.setLayoutManager(new LinearLayoutManager(this));

        // Back button
        findViewById(R.id.btn_back).setOnClickListener(v -> finish());

        // Clear history
        findViewById(R.id.btn_clear_history).setOnClickListener(v -> {
            new AlertDialog.Builder(this)
                .setTitle("Clear History")
                .setMessage("Are you sure you want to clear all translation history?")
                .setPositiveButton("Clear", (d, w) -> {
                    history.clearAll();
                    refreshList();
                })
                .setNegativeButton("Cancel", null)
                .show();
        });

        setupBottomNav();
        refreshList();
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshList();
    }

    private void refreshList() {
        List<TranslationHistory.Entry> entries = history.getAll();

        if (entries.isEmpty()) {
            recyclerView.setVisibility(View.GONE);
            emptyState.setVisibility(View.VISIBLE);
        } else {
            recyclerView.setVisibility(View.VISIBLE);
            emptyState.setVisibility(View.GONE);

            adapter = new HistoryAdapter(entries);
            recyclerView.setAdapter(adapter);
        }
    }

    private void setupBottomNav() {
        BottomNavigationView nav = findViewById(R.id.bottom_nav);
        nav.setSelectedItemId(R.id.nav_history);

        nav.setOnItemSelectedListener(item -> {
            int id = item.getItemId();
            if (id == R.id.nav_home) {
                startActivity(new Intent(this, HomeActivity.class));
                finish();
                return true;
            } else if (id == R.id.nav_translate) {
                startActivity(new Intent(this, TranslateActivity.class));
                return true;
            } else if (id == R.id.nav_history) {
                return true;
            } else if (id == R.id.nav_settings) {
                startActivity(new Intent(this, SettingsActivity.class));
                return true;
            }
            return false;
        });
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (ttsManager != null) ttsManager.shutdown();
    }

    // --- RecyclerView Adapter ---

    private class HistoryAdapter extends RecyclerView.Adapter<HistoryAdapter.ViewHolder> {

        private final List<TranslationHistory.Entry> entries;

        HistoryAdapter(List<TranslationHistory.Entry> entries) {
            this.entries = entries;
        }

        @NonNull
        @Override
        public ViewHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
            View view = LayoutInflater.from(parent.getContext())
                .inflate(R.layout.item_history, parent, false);
            return new ViewHolder(view);
        }

        @Override
        public void onBindViewHolder(@NonNull ViewHolder holder, int position) {
            TranslationHistory.Entry entry = entries.get(position);

            holder.icon.setText(entry.translation.length() > 2
                ? entry.translation.substring(0, 2).toUpperCase()
                : entry.translation.toUpperCase());

            holder.translation.setText(entry.translation);
            holder.confidence.setText(String.format("%.0f%% confidence", entry.confidence * 100));
            holder.time.setText(entry.timestamp);

            holder.btnSpeak.setOnClickListener(v -> ttsManager.speak(entry.translation));
        }

        @Override
        public int getItemCount() {
            return entries.size();
        }

        class ViewHolder extends RecyclerView.ViewHolder {
            TextView icon, translation, confidence, time;
            ImageButton btnSpeak;

            ViewHolder(@NonNull View itemView) {
                super(itemView);
                icon = itemView.findViewById(R.id.history_icon);
                translation = itemView.findViewById(R.id.history_translation);
                confidence = itemView.findViewById(R.id.history_confidence);
                time = itemView.findViewById(R.id.history_time);
                btnSpeak = itemView.findViewById(R.id.btn_speak_item);
            }
        }
    }
}

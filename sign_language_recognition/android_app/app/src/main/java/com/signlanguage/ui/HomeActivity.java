package com.signlanguage.ui;

import android.content.Intent;
import android.content.SharedPreferences;
import android.os.Bundle;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.TextView;

import androidx.appcompat.app.AppCompatActivity;

import com.google.android.material.bottomnavigation.BottomNavigationView;
import com.google.android.material.card.MaterialCardView;
import com.signlanguage.R;
import com.signlanguage.utils.TranslationHistory;

import java.util.List;

/**
 * Home dashboard showing greeting, quick-start translate button,
 * stats, and recent translation history.
 */
public class HomeActivity extends AppCompatActivity {

    private SharedPreferences prefs;
    private TranslationHistory history;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_home);

        prefs = getSharedPreferences("signify_prefs", MODE_PRIVATE);
        history = new TranslationHistory(this);

        setupGreeting();
        setupTranslateCard();
        setupBottomNav();
    }

    @Override
    protected void onResume() {
        super.onResume();
        updateStats();
        updateRecentHistory();
    }

    private void setupGreeting() {
        String name = prefs.getString("user_name", "User");
        TextView greeting = findViewById(R.id.text_greeting);
        greeting.setText(getString(R.string.home_greeting, name));

        TextView avatar = findViewById(R.id.avatar_text);
        avatar.setText(name.isEmpty() ? "U" : name.substring(0, 1).toUpperCase());
    }

    private void setupTranslateCard() {
        MaterialCardView card = findViewById(R.id.card_translate);
        card.setOnClickListener(v -> {
            startActivity(new Intent(this, TranslateActivity.class));
        });
    }

    private void updateStats() {
        List<TranslationHistory.Entry> entries = history.getAll();
        TextView statTranslations = findViewById(R.id.stat_translations);
        statTranslations.setText(String.valueOf(entries.size()));
    }

    private void updateRecentHistory() {
        LinearLayout recentList = findViewById(R.id.recent_list);
        TextView noHistory = findViewById(R.id.text_no_history);

        List<TranslationHistory.Entry> entries = history.getRecent(3);

        // Clear old dynamic views (keep the empty state text)
        for (int i = recentList.getChildCount() - 1; i >= 0; i--) {
            View child = recentList.getChildAt(i);
            if (child.getId() != R.id.text_no_history) {
                recentList.removeViewAt(i);
            }
        }

        if (entries.isEmpty()) {
            noHistory.setVisibility(View.VISIBLE);
        } else {
            noHistory.setVisibility(View.GONE);

            for (TranslationHistory.Entry entry : entries) {
                View itemView = createHistoryItem(entry);
                recentList.addView(itemView);
            }
        }

        // View All link
        findViewById(R.id.text_view_all).setOnClickListener(v -> {
            startActivity(new Intent(this, HistoryActivity.class));
        });
    }

    private View createHistoryItem(TranslationHistory.Entry entry) {
        LinearLayout item = new LinearLayout(this);
        item.setOrientation(LinearLayout.HORIZONTAL);
        item.setPadding(0, 12, 0, 12);
        item.setGravity(android.view.Gravity.CENTER_VERTICAL);

        // Sign indicator chip
        TextView chip = new TextView(this);
        chip.setText(entry.translation.length() > 2
            ? entry.translation.substring(0, 2).toUpperCase()
            : entry.translation.toUpperCase());
        chip.setBackground(getDrawable(R.drawable.bg_chip));
        chip.setTextColor(getColor(R.color.primary));
        chip.setTextSize(12);
        chip.setGravity(android.view.Gravity.CENTER);
        int chipSize = (int) (40 * getResources().getDisplayMetrics().density);
        LinearLayout.LayoutParams chipParams = new LinearLayout.LayoutParams(chipSize, chipSize);
        chipParams.setMarginEnd((int) (12 * getResources().getDisplayMetrics().density));
        chip.setLayoutParams(chipParams);

        // Text content
        LinearLayout textContainer = new LinearLayout(this);
        textContainer.setOrientation(LinearLayout.VERTICAL);
        textContainer.setLayoutParams(new LinearLayout.LayoutParams(
            0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));

        TextView translationText = new TextView(this);
        translationText.setText(entry.translation);
        translationText.setTextColor(getColor(R.color.text_primary));
        translationText.setTextSize(15);

        TextView timeText = new TextView(this);
        timeText.setText(entry.timestamp);
        timeText.setTextColor(getColor(R.color.text_hint));
        timeText.setTextSize(12);

        textContainer.addView(translationText);
        textContainer.addView(timeText);

        item.addView(chip);
        item.addView(textContainer);

        return item;
    }

    private void setupBottomNav() {
        BottomNavigationView nav = findViewById(R.id.bottom_nav);
        nav.setSelectedItemId(R.id.nav_home);

        nav.setOnItemSelectedListener(item -> {
            int id = item.getItemId();
            if (id == R.id.nav_home) {
                return true;
            } else if (id == R.id.nav_translate) {
                startActivity(new Intent(this, TranslateActivity.class));
                return true;
            } else if (id == R.id.nav_history) {
                startActivity(new Intent(this, HistoryActivity.class));
                return true;
            } else if (id == R.id.nav_settings) {
                startActivity(new Intent(this, SettingsActivity.class));
                return true;
            }
            return false;
        });
    }
}

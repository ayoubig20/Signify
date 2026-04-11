package com.signlanguage.ui;

import android.content.Intent;
import android.content.SharedPreferences;
import android.os.Bundle;
import android.widget.TextView;

import androidx.appcompat.app.AppCompatActivity;

import com.google.android.material.switchmaterial.SwitchMaterial;
import com.signlanguage.R;
import com.signlanguage.auth.LoginActivity;

/**
 * Settings screen with user profile, TTS toggle,
 * performance overlay toggle, and sign out.
 */
public class SettingsActivity extends AppCompatActivity {

    private SharedPreferences prefs;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_settings);

        prefs = getSharedPreferences("signify_prefs", MODE_PRIVATE);

        // Back button
        findViewById(R.id.btn_back).setOnClickListener(v -> finish());

        setupProfile();
        setupToggles();
        setupSignOut();
    }

    private void setupProfile() {
        String name = prefs.getString("user_name", "User");
        String email = prefs.getString("user_email", "");

        TextView avatar = findViewById(R.id.settings_avatar);
        avatar.setText(name.isEmpty() ? "U" : name.substring(0, 1).toUpperCase());

        TextView nameText = findViewById(R.id.settings_name);
        nameText.setText(name);

        TextView emailText = findViewById(R.id.settings_email);
        emailText.setText(email);
    }

    private void setupToggles() {
        // Auto-speak toggle
        SwitchMaterial autoSpeak = findViewById(R.id.switch_auto_speak);
        autoSpeak.setChecked(prefs.getBoolean("auto_speak", false));
        autoSpeak.setOnCheckedChangeListener((btn, checked) ->
            prefs.edit().putBoolean("auto_speak", checked).apply()
        );

        // Performance overlay toggle
        SwitchMaterial perfOverlay = findViewById(R.id.switch_perf_overlay);
        perfOverlay.setChecked(prefs.getBoolean("show_perf_overlay", false));
        perfOverlay.setOnCheckedChangeListener((btn, checked) ->
            prefs.edit().putBoolean("show_perf_overlay", checked).apply()
        );
    }

    private void setupSignOut() {
        findViewById(R.id.btn_sign_out).setOnClickListener(v -> {
            prefs.edit()
                .putBoolean("is_logged_in", false)
                .remove("user_name")
                .remove("user_email")
                .remove("is_guest")
                .apply();

            Intent intent = new Intent(this, LoginActivity.class);
            intent.setFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
            startActivity(intent);
            finish();
        });
    }
}

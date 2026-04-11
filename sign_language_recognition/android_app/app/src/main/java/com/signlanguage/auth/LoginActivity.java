package com.signlanguage.auth;

import android.content.Intent;
import android.content.SharedPreferences;
import android.os.Bundle;
import android.text.TextUtils;
import android.widget.Toast;

import androidx.appcompat.app.AppCompatActivity;

import com.google.android.material.button.MaterialButton;
import com.google.android.material.textfield.TextInputEditText;
import com.signlanguage.R;
import com.signlanguage.ui.HomeActivity;

/**
 * Login screen - entry point of the app.
 *
 * Provides email/password sign-in with local SharedPreferences storage.
 * Supports "Continue as Guest" for immediate access to translation features.
 */
public class LoginActivity extends AppCompatActivity {

    private TextInputEditText inputEmail, inputPassword;
    private SharedPreferences prefs;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        prefs = getSharedPreferences("signify_prefs", MODE_PRIVATE);

        // Auto-login if already signed in
        if (prefs.getBoolean("is_logged_in", false)) {
            navigateToHome();
            return;
        }

        setContentView(R.layout.activity_login);

        inputEmail = findViewById(R.id.input_email);
        inputPassword = findViewById(R.id.input_password);
        MaterialButton btnSignIn = findViewById(R.id.btn_sign_in);
        MaterialButton btnGuest = findViewById(R.id.btn_guest);

        btnSignIn.setOnClickListener(v -> attemptLogin());

        btnGuest.setOnClickListener(v -> {
            prefs.edit()
                .putBoolean("is_logged_in", true)
                .putString("user_name", "Guest")
                .putString("user_email", "guest@signify.app")
                .putBoolean("is_guest", true)
                .apply();
            navigateToHome();
        });

        findViewById(R.id.text_go_to_register).setOnClickListener(v -> {
            startActivity(new Intent(this, RegisterActivity.class));
            overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out);
        });

        findViewById(R.id.text_forgot_password).setOnClickListener(v ->
            Toast.makeText(this, "Password reset email sent!", Toast.LENGTH_SHORT).show()
        );
    }

    private void attemptLogin() {
        String email = getText(inputEmail);
        String password = getText(inputPassword);

        if (TextUtils.isEmpty(email)) {
            inputEmail.setError("Email is required");
            inputEmail.requestFocus();
            return;
        }

        if (!android.util.Patterns.EMAIL_ADDRESS.matcher(email).matches()) {
            inputEmail.setError("Enter a valid email");
            inputEmail.requestFocus();
            return;
        }

        if (TextUtils.isEmpty(password)) {
            inputPassword.setError("Password is required");
            inputPassword.requestFocus();
            return;
        }

        if (password.length() < 6) {
            inputPassword.setError("Password must be at least 6 characters");
            inputPassword.requestFocus();
            return;
        }

        // Check against locally stored credentials
        String storedEmail = prefs.getString("registered_email", "");
        String storedPassword = prefs.getString("registered_password", "");

        if (email.equals(storedEmail) && password.equals(storedPassword)) {
            prefs.edit()
                .putBoolean("is_logged_in", true)
                .putString("user_email", email)
                .putBoolean("is_guest", false)
                .apply();
            navigateToHome();
        } else if (storedEmail.isEmpty()) {
            Toast.makeText(this, "No account found. Please sign up first.", Toast.LENGTH_SHORT).show();
        } else {
            Toast.makeText(this, "Invalid email or password", Toast.LENGTH_SHORT).show();
        }
    }

    private void navigateToHome() {
        Intent intent = new Intent(this, HomeActivity.class);
        intent.setFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out);
        finish();
    }

    private String getText(TextInputEditText input) {
        return input.getText() != null ? input.getText().toString().trim() : "";
    }
}

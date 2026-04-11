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
 * Registration screen for new users.
 *
 * Collects name, email, and password. Stores credentials locally
 * using SharedPreferences for offline-first operation.
 */
public class RegisterActivity extends AppCompatActivity {

    private TextInputEditText inputName, inputEmail, inputPassword, inputConfirmPassword;
    private SharedPreferences prefs;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_register);

        prefs = getSharedPreferences("signify_prefs", MODE_PRIVATE);

        inputName = findViewById(R.id.input_name);
        inputEmail = findViewById(R.id.input_email);
        inputPassword = findViewById(R.id.input_password);
        inputConfirmPassword = findViewById(R.id.input_confirm_password);
        MaterialButton btnSignUp = findViewById(R.id.btn_sign_up);

        btnSignUp.setOnClickListener(v -> attemptRegister());

        findViewById(R.id.btn_back).setOnClickListener(v -> {
            finish();
            overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out);
        });

        findViewById(R.id.text_go_to_login).setOnClickListener(v -> {
            finish();
            overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out);
        });
    }

    private void attemptRegister() {
        String name = getText(inputName);
        String email = getText(inputEmail);
        String password = getText(inputPassword);
        String confirmPassword = getText(inputConfirmPassword);

        if (TextUtils.isEmpty(name)) {
            inputName.setError("Name is required");
            inputName.requestFocus();
            return;
        }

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

        if (!password.equals(confirmPassword)) {
            inputConfirmPassword.setError("Passwords do not match");
            inputConfirmPassword.requestFocus();
            return;
        }

        // Store user locally
        prefs.edit()
            .putString("registered_name", name)
            .putString("registered_email", email)
            .putString("registered_password", password)
            .putString("user_name", name)
            .putString("user_email", email)
            .putBoolean("is_logged_in", true)
            .putBoolean("is_guest", false)
            .apply();

        Toast.makeText(this, "Account created successfully!", Toast.LENGTH_SHORT).show();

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

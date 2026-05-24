from __future__ import annotations

from llmkg.privacy import SecretFilter


class TestSecretFilter:
    def test_openai_key_redacted(self):
        text = "Use this key: sk-1234567890abcdefghijklmnopqrstuvwxyz"
        result = SecretFilter.redact(text)
        assert "sk-1234" not in result
        assert "[REDACTED]" in result

    def test_anthropic_key_redacted(self):
        text = "export ANTHROPIC_API_KEY=sk-ant-abc123-xxxxxxxxxxxxxxxxxxxxxxxx"
        result = SecretFilter.redact(text)
        assert "sk-ant-" not in result
        assert "[REDACTED]" in result

    def test_github_token_redacted(self):
        text = "token: ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij"
        result = SecretFilter.redact(text)
        assert "ghp_" not in result

    def test_aws_key_redacted(self):
        text = "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE"
        result = SecretFilter.redact(text)
        assert "AKIA" not in result

    def test_password_field_redacted(self):
        text = "password = my_secret_p@ss123"
        result = SecretFilter.redact(text)
        assert "my_secret" not in result

    def test_connection_string_redacted(self):
        text = "DATABASE_URL=postgres://user:pass@host:5432/db"
        result = SecretFilter.redact(text)
        assert "postgres://" not in result

    def test_private_key_redacted(self):
        text = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEpQIBAAKCAQ...\n"
            "-----END RSA PRIVATE KEY-----"
        )
        result = SecretFilter.redact(text)
        assert "BEGIN RSA PRIVATE KEY" not in result

    def test_bearer_token_redacted(self):
        text = "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.xxxxx"
        result = SecretFilter.redact(text)
        assert "eyJhbG" not in result

    def test_normal_text_unchanged(self):
        text = "We decided to use JWT refresh tokens for auth. Session expires after 24 hours."
        result = SecretFilter.redact(text)
        assert result == text

    def test_contains_secrets_detection(self):
        assert SecretFilter.contains_secrets("key: sk-abcdefghijklmnopqrstuvwxyz") is True
        assert SecretFilter.contains_secrets("normal text about auth patterns") is False

    def test_multiple_secrets_in_one_text(self):
        text = """
        OPENAI_KEY=sk-abcdefghijklmnopqrstuvwxyz
        DATABASE=postgres://admin:hunter2@db.example.com/prod
        PASSWORD=supersecret123
        """
        result = SecretFilter.redact(text)
        assert result.count("[REDACTED]") >= 3

    def test_preserves_surrounding_context(self):
        text = "Set password = hunter2 in config file"
        result = SecretFilter.redact(text)
        assert "Set" in result
        assert "in config file" in result
        assert "hunter2" not in result

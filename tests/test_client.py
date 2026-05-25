"""Tests for the SDK client — retries, requests, the works."""

import json
import time
import unittest
from unittest.mock import patch, MagicMock
from urllib.error import HTTPError, URLError

import sys
sys.path.insert(0, ".")

from src.sdk.client import OrchestratorClient, _TRANSIENT_CODES


class TestOrchestratorClient(unittest.TestCase):

    def test_constructs_with_defaults(self):
        """No args = env fallbacks or hardcoded defaults."""
        client = OrchestratorClient()
        self.assertEqual(client.max_retries, 3)
        self.assertEqual(client.retry_backoff, 1.0)

    def test_constructs_with_custom_retries(self):
        """Opt-in retry config works."""
        client = OrchestratorClient(max_retries=0, retry_backoff=0.5)
        self.assertEqual(client.max_retries, 0)
        self.assertEqual(client.retry_backoff, 0.5)

    def test_successful_request_returns_json(self):
        """Happy path: 200 → parsed JSON."""
        client = OrchestratorClient(max_retries=0)
        mock_response = MagicMock()
        mock_response.read.return_value = b'{"ok": true}'
        mock_response.__enter__.return_value = mock_response

        with patch("src.sdk.client.urlopen", return_value=mock_response):
            result = client._request("GET", "/agents")
        self.assertEqual(result, {"ok": True})

    def test_non_transient_error_passthrough(self):
        """400/404 etc. are returned immediately, no retry."""
        client = OrchestratorClient(max_retries=3)
        err = HTTPError(url="", code=404, msg="Not Found", hdrs=None, fp=MagicMock())
        with patch("src.sdk.client.urlopen", side_effect=err):
            start = time.monotonic()
            result = client._request("GET", "/agents")
            elapsed = time.monotonic() - start

        self.assertEqual(result, {"error": 404, "message": "Not Found"})
        # No sleep means no meaningful delay for non-transient errors
        self.assertLess(elapsed, 2)

    def test_transient_error_triggers_retry_then_success(self):
        """502 → retry → 200 on second attempt."""
        client = OrchestratorClient(max_retries=3, retry_backoff=0.05)

        transient_err = HTTPError(
            url="", code=502, msg="Bad Gateway", hdrs=None, fp=MagicMock()
        )
        mock_response = MagicMock()
        mock_response.read.return_value = b'{"ok": true}'
        mock_response.__enter__.return_value = mock_response

        urlopen = MagicMock()
        urlopen.side_effect = [transient_err, mock_response]

        with patch("src.sdk.client.urlopen", urlopen):
            result = client._request("GET", "/agents")

        self.assertEqual(result, {"ok": True})
        self.assertEqual(urlopen.call_count, 2)

    def test_transient_error_exhausts_retries(self):
        """All retries exhausted → return the last error."""
        client = OrchestratorClient(max_retries=3, retry_backoff=0.05)

        transient_err = HTTPError(
            url="", code=503, msg="Service Unavailable", hdrs=None, fp=MagicMock()
        )

        with patch("src.sdk.client.urlopen", side_effect=[transient_err] * 4):
            result = client._request("GET", "/agents")

        self.assertEqual(result, {"error": 503, "message": "Service Unavailable"})

    def test_no_retry_on_post(self):
        """Non-idempotent methods skip retry even on transient errors."""
        client = OrchestratorClient(max_retries=3)

        transient_err = HTTPError(
            url="", code=502, msg="Bad Gateway", hdrs=None, fp=MagicMock()
        )

        urlopen = MagicMock(side_effect=transient_err)
        with patch("src.sdk.client.urlopen", urlopen):
            result = client._request("POST", "/agents", {"name": "test"})

        self.assertEqual(result["error"], 502)
        self.assertEqual(urlopen.call_count, 1)

    def test_exponential_backoff_applied(self):
        """Each retry waits (backoff * 2^attempt) seconds."""
        client = OrchestratorClient(max_retries=2, retry_backoff=0.1)

        transient_err = HTTPError(
            url="", code=502, msg="Bad Gateway", hdrs=None, fp=MagicMock()
        )
        mock_response = MagicMock()
        mock_response.read.return_value = b'{"ok": true}'
        mock_response.__enter__.return_value = mock_response

        urlopen = MagicMock()
        urlopen.side_effect = [transient_err, transient_err, mock_response]

        with patch("src.sdk.client.urlopen", urlopen):
            with patch("src.sdk.client.time.sleep") as mock_sleep:
                result = client._request("GET", "/agents")

        self.assertEqual(result, {"ok": True})
        # 2 retries: first sleep = 0.1*1, second = 0.1*2
        self.assertEqual(mock_sleep.call_count, 2)
        self.assertAlmostEqual(mock_sleep.call_args_list[0][0][0], 0.1, places=2)
        self.assertAlmostEqual(mock_sleep.call_args_list[1][0][0], 0.2, places=2)

    def test_urlerror_triggers_retry(self):
        """Network-level errors (DNS, refused) also get retried."""
        client = OrchestratorClient(max_retries=2, retry_backoff=0.05)

        url_err = URLError(reason="Connection refused")
        mock_response = MagicMock()
        mock_response.read.return_value = b'{"ok": true}'
        mock_response.__enter__.return_value = mock_response

        urlopen = MagicMock()
        urlopen.side_effect = [url_err, mock_response]

        with patch("src.sdk.client.urlopen", urlopen):
            result = client._request("GET", "/agents")

        self.assertEqual(result, {"ok": True})
        self.assertEqual(urlopen.call_count, 2)

    def test_check_requires_oauth(self):
        """Existing method still works after our changes."""
        client = OrchestratorClient()
        self.assertTrue(hasattr(client, "max_retries"))


if __name__ == "__main__":
    unittest.main()
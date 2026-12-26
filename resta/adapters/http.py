"""Small JSON client for the optional retrieval and generation HTTP contract."""

import json
from http.client import HTTPConnection, HTTPSConnection
from urllib.parse import urlsplit


class HTTPService:
    """Expose a remote graph retriever as a Python host for the generic adapter."""

    def __init__(
        self,
        base_url: str,
        *,
        retrieve_path="/retrieve",
        generate_path="/generate",
        headers=None,
        timeout=30,
    ):
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
            raise ValueError("Provide an HTTP(S) service URL without credentials")
        if url.query or url.fragment or timeout <= 0:
            raise ValueError("Use a base URL without query or fragment and a positive timeout")
        self.connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
        self.hostname, self.port, self.timeout = url.hostname, url.port, timeout
        self.headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **(headers or {}),
        }
        prefix = url.path.rstrip("/")
        self.retrieve_path = prefix + "/" + retrieve_path.lstrip("/")
        self.generate_path = prefix + "/" + generate_path.lstrip("/")

    def _post(self, path, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        connection = self.connection(self.hostname, self.port, timeout=self.timeout)
        try:
            connection.request("POST", path, body=body, headers=self.headers)
            response = connection.getresponse()
            if not 200 <= response.status < 300:
                raise RuntimeError(f"RESTA service returned HTTP {response.status}")
            return json.loads(response.read())
        finally:
            connection.close()

    def retrieve(self, question, **options):
        return self._post(self.retrieve_path, {**options, "question": question})

    def generate(self, question, evidence_text):
        result = self._post(self.generate_path, {"question": question, "context": evidence_text})
        if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
            raise ValueError("Expected an answer string in the HTTP response")
        return result["answer"]

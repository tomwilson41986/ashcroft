"""The report email: short lines, STARTTLS then SSL, the failing step named (synthetic servers, unit test)."""
import smtplib

import ultra_betting.reporting.daily_report as dr


class _Server:
    log = []
    fail_at = {}                     # (cls name, step) -> exception

    def __init__(self, host, port, timeout=None):
        self.name = type(self).__name__
        self.port = port
        self._step("connect")

    def _step(self, step):
        _Server.log.append((self.name, self.port, step))
        exc = _Server.fail_at.get((self.name, step))
        if exc:
            raise exc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def ehlo(self):
        self._step("ehlo")

    def starttls(self):
        self._step("starttls")

    def login(self, u, p):
        self._step("login")

    def send_message(self, msg):
        _Server.sent = msg
        self._step("send")


class SMTP(_Server):
    pass


class SMTP_SSL(_Server):
    pass


def _setup(monkeypatch, fail_at):
    _Server.log, _Server.fail_at = [], fail_at
    monkeypatch.setattr(dr.smtplib, "SMTP", SMTP)
    monkeypatch.setattr(dr.smtplib, "SMTP_SSL", SMTP_SSL)
    monkeypatch.setattr(dr, "SMTP_USER", "u")
    monkeypatch.setattr(dr, "SMTP_PASS", "p")
    monkeypatch.setattr(dr, "SMTP_PORT", 587)


def test_long_report_goes_in_short_lines(monkeypatch):
    _setup(monkeypatch, {})
    assert dr.send_email_report("<p>" + "x" * 20000 + "</p>", subject="s")
    raw = _Server.sent.as_string()
    assert max(len(line) for line in raw.splitlines()) <= 998
    assert [s for _, _, s in _Server.log] == ["connect", "ehlo", "starttls", "ehlo", "login", "send"]


def test_falls_back_to_ssl_and_names_the_step(monkeypatch, caplog):
    _setup(monkeypatch, {("SMTP", "starttls"): smtplib.SMTPServerDisconnected("Connection unexpectedly closed")})
    assert dr.send_email_report("<p>hi</p>", subject="s")
    assert ("SMTP_SSL", 465, "send") in _Server.log
    assert "STARTTLS port 587, at starttls: SMTPServerDisconnected" in caplog.text


def test_both_fail_returns_false(monkeypatch, caplog):
    _setup(monkeypatch, {("SMTP", "login"): smtplib.SMTPAuthenticationError(535, b"bad"),
                         ("SMTP_SSL", "connect"): OSError("refused")})
    assert dr.send_email_report("<p>hi</p>") is False
    assert "at login: SMTPAuthenticationError" in caplog.text and "SSL port 465, at connect: OSError" in caplog.text

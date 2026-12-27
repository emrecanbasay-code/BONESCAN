"""python -m unittest tests.test_tunel  (ağ ve ngrok gerekmez)"""
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tunel  # noqa: E402

OK = """print('t=1 lvl=info msg="started tunnel" url=https://ab-c.ngrok-free.app', flush=True)"""
NO_TOKEN = """print('t=1 lvl=eror msg="failed" err="ERR_NGROK_4018"', flush=True)"""
IN_USE = NO_TOKEN.replace("4018", "334")


class TunnelTest(unittest.TestCase):
    def fake_ngrok(self, *scripts):
        """Her açılışta sıradaki betik çalışır; tüneli açan betik açık kalır."""
        real, todo = tunel.subprocess.Popen, list(scripts)

        def popen(cmd, **kw):
            if cmd[0] != "ngrok":  # Windows'ta tunel.stop taskkill çağırır
                return real(cmd, **kw)
            self.assertIn("--inspect=false", cmd)
            return real([sys.executable, "-c", todo.pop(0) + "\nimport time; time.sleep(30)"], **kw)

        return mock.patch.multiple(tunel.subprocess, Popen=popen, run=mock.DEFAULT)

    def start(self, *scripts, token="cr_" + "a" * 30):
        with self.fake_ngrok(*scripts) as m, mock.patch.object(tunel, "find_ngrok", lambda: "ngrok"), \
                mock.patch("builtins.input", lambda _: token), mock.patch("builtins.print"):
            process, address = tunel.start(7860)
            process.terminate()
            process.wait()
            process.stdout.close()
            return address, m["run"]

    def test_address(self):
        address, run = self.start(OK)
        self.assertEqual(address, "https://ab-c.ngrok-free.app")
        run.assert_not_called()

    def test_asks_for_token_once(self):
        address, run = self.start(NO_TOKEN, OK, token="ngrok config add-authtoken " + "x" * 30)
        self.assertEqual(address, "https://ab-c.ngrok-free.app")
        self.assertEqual(run.call_args[0][0][-1], "x" * 30)
        with self.assertRaises(SystemExit):
            self.start(NO_TOKEN, NO_TOKEN)

    def test_address_in_use(self):
        with self.assertRaisesRegex(SystemExit, "başka bir"):
            self.start(IN_USE)

    def test_stop_kills_children_on_windows(self):
        with mock.patch.object(tunel.os, "name", "nt"), mock.patch.object(tunel.subprocess, "call") as call:
            tunel.stop(mock.Mock(pid=42))
        self.assertEqual(call.call_args[0][0], ["taskkill", "/PID", "42", "/T", "/F"])

    def test_password_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sifre.txt"
            first = tunel.load_password(path)
            self.assertRegex(first, r"^[a-z2-9]{4}(-[a-z2-9]{4}){3}$")
            self.assertEqual(tunel.load_password(path), first)
            path.write_text("kisa")
            with self.assertRaises(SystemExit):
                tunel.load_password(path)

    def test_busy_port(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            with self.assertRaises(SystemExit):
                tunel.require_free_port(s.getsockname()[1])


if __name__ == "__main__":
    unittest.main()

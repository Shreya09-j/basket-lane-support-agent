"""Run the tests. If they all pass, start the chatbot and open it in the browser."""
import subprocess
import sys
import threading
import webbrowser

URL = "http://localhost:8000"


def main() -> int:
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q"])
    if tests.returncode != 0:
        print("Some tests failed, so the chatbot was not started.")
        return tests.returncode

    # Open the browser 2 seconds after the server starts
    threading.Timer(2.0, webbrowser.open, args=[URL]).start()
    print(f"All tests passed. Chatbot running at {URL} (press Ctrl+C to stop)")
    try:
        return subprocess.call([sys.executable, "demo/server.py"])
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
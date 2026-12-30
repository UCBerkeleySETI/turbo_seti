"""turbo_seti must import and load drift index tables without pkg_resources (removed in setuptools 82+)."""
import subprocess
import sys


def test_import_and_drift_indexes_without_pkg_resources():
    script = (
        "import sys\n"
        "import blimpy\n"
        "sys.modules['pkg_resources'] = None\n"
        "import turbo_seti\n"
        "from turbo_seti.find_doppler.data_handler import DATAH5\n"
        "obj = object.__new__(DATAH5)\n"
        "obj.tsteps = 16\n"
        "obj.tsteps_valid = 16\n"
        "idx = obj.load_drift_indexes()\n"
        "assert len(idx) == 16\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

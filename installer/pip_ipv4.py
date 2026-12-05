"""Run pip with an IPv4 fallback for name resolution.

Some Windows machines get only IPv6 records for pypi.org without an IPv6 route, and pip fails with
"getaddrinfo failed". If normal resolution fails, retry with IPv4 only. Call it like pip:
  python pip_ipv4.py install -r requirements.txt
"""
import runpy
import socket
import sys

_original = socket.getaddrinfo


def _with_ipv4(host, port, family=0, *args, **kwargs):
    try:
        return _original(host, port, family, *args, **kwargs)
    except socket.gaierror:
        if family not in (0, socket.AF_UNSPEC):
            raise
        return _original(host, port, socket.AF_INET, *args, **kwargs)


socket.getaddrinfo = _with_ipv4
sys.argv = ["pip"] + sys.argv[1:]
runpy.run_module("pip", run_name="__main__", alter_sys=True)
